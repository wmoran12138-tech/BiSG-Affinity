"""Offline ESM2 and PDB features, aligned to the supplied experimental sequence."""
import hashlib
import math
import tempfile
from pathlib import Path

import numpy as np
import torch
from Bio.Align import PairwiseAligner
from Bio.PDB import PDBParser, PDBIO, Select
from Bio.PDB.DSSP import DSSP
from Bio.PDB.Polypeptide import protein_letters_3to1
from Bio.PDB.vectors import calc_dihedral
from scipy.spatial import cKDTree

SCHEMA = 'ppi_geometry21_v1'
AA = set('ACDEFGHIKLMNPQRSTVWY')
SS = 'HBEGITS-'


def sequence_text(value):
    value = ''.join(value.split()).upper()
    if not value or set(value) - AA:
        raise ValueError('Sequence must contain standard amino acids only; check unknowns/modifications')
    return value


def sha_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_chain(pdb, sequence=None, chain_id=''):
    structure = PDBParser(QUIET=True).get_structure('protein', str(pdb))
    model = next(structure.get_models())
    chains = {}
    for chain in model:
        residues = [r for r in chain if r.id[0] == ' ' and r.resname in protein_letters_3to1]
        if residues:
            chains[chain.id] = residues
    if chain_id:
        if chain_id not in chains:
            raise ValueError(f'Chain {chain_id!r} not found in {pdb}')
    elif len(chains) == 1:
        chain_id = next(iter(chains))
    else:
        raise ValueError(f'{pdb}: multiple/no protein chains; specify chain in proteins.csv')
    residues = chains[chain_id]
    observed = ''.join(protein_letters_3to1[r.resname] for r in residues)
    if sequence is None:
        return model, chain_id, residues, observed, list(range(len(observed)))
    if sequence == observed:
        mapping = list(range(len(sequence)))
    else:
        aligner = PairwiseAligner(mode='global', match_score=2, mismatch_score=-100,
                                 open_gap_score=-3, extend_gap_score=-0.1)
        alignments = aligner.align(sequence, observed)
        if len(alignments) != 1:
            raise ValueError(f'{pdb}: ambiguous residue alignment; provide matching sequence/structure')
        alignment = alignments[0]
        mapping = [-1] * len(observed)
        for target, query in zip(*alignment.aligned):
            for i, j in zip(range(*target), range(*query)):
                if sequence[i] != observed[j]:
                    raise ValueError(f'{pdb}: sequence/structure substitution at position {i+1}')
                mapping[j] = i
        if -1 in mapping:
            raise ValueError(f'{pdb}: structure has residues absent from the input sequence')
    return model, chain_id, residues, observed, mapping


class ChainOnly(Select):
    def __init__(self, chain_id):
        self.chain_id = chain_id

    def accept_chain(self, chain):
        return chain.id == self.chain_id

    def accept_residue(self, residue):
        return residue.id[0] == ' ' and residue.resname in protein_letters_3to1


def structure_features(pdb, sequence, chain_id='', radius=10., dssp_binary='mkdssp'):
    if radius <= 0:
        raise ValueError('radius must be positive')
    model, chain_id, residues, _, mapping = load_chain(pdb, sequence, chain_id)
    length = len(sequence)
    geom = np.zeros((length, 21), dtype=np.float32)
    coordinates = np.zeros((length, 3), dtype=np.float32)
    valid = np.zeros(length, dtype=bool)
    residue_map = [None] * length
    # Always compute accessibility and DSSP on the selected chain alone.
    with tempfile.TemporaryDirectory(prefix='ppi-dssp-') as temporary:
        single_chain = Path(temporary) / 'chain.pdb'
        writer = PDBIO()
        writer.set_structure(model)
        writer.save(str(single_chain), ChainOnly(chain_id))
        single_chain.write_text('HEADER    PPI SINGLE CHAIN\n' + single_chain.read_text())
        parsed = PDBParser(QUIET=True).get_structure('chain', str(single_chain))[0]
        dssp = DSSP(parsed, str(single_chain), dssp=dssp_binary, acc_array='Sander')
    for index, residue in enumerate(residues):
        i = mapping[index]
        residue_map[i] = [chain_id, int(residue.id[1]), residue.id[2]]
        if 'CA' not in residue:
            continue
        coordinates[i] = residue['CA'].coord
        valid[i] = np.isfinite(coordinates[i]).all()
        confidence = float(residue['CA'].bfactor)
        if not 0 <= confidence <= 100:
            raise ValueError('Expected ColabFold pLDDT in PDB B-factor column (0..100)')
        geom[i, 19] = confidence / 100.
        key = (chain_id, residue.id)
        if key in dssp:
            values = dssp[key]
            ss = values[2]
            # DSSP 4 adds P (polyproline helix); our fixed 8-state schema
            # explicitly merges it into other/coil, rather than adding a channel.
            if ss == 'P':
                ss = '-'
            if ss not in SS:
                raise ValueError(f'Unsupported DSSP state {ss!r}; expected 8-state DSSP')
            geom[i, 9 + SS.index(ss)] = 1
            rsa = float(values[3])
            if not math.isfinite(rsa):
                raise ValueError('Non-finite DSSP RSA')
            geom[i, 17] = np.clip(rsa, 0, 1)
            geom[i, 20] = 1  # DSSP property validity, distinct from coordinate validity

        def connected(left, right, left_position, right_position):
            return (right_position == left_position + 1 and 'C' in left and 'N' in right
                    and float(np.linalg.norm(left['C'].coord - right['N'].coord)) < 1.8)

        angle_atoms = [None, None, None]
        if index > 0 and connected(residues[index-1], residue, mapping[index-1], i):
            previous = residues[index-1]
            if all(a in residue for a in ('N', 'CA', 'C')):
                angle_atoms[0] = [previous['C'], residue['N'], residue['CA'], residue['C']]
            if 'CA' in previous and 'CA' in residue:
                angle_atoms[2] = [previous['CA'], previous['C'], residue['N'], residue['CA']]
        if index+1 < len(residues) and connected(residue, residues[index+1], i, mapping[index+1]):
            if all(a in residue for a in ('N', 'CA', 'C')):
                angle_atoms[1] = [residue['N'], residue['CA'], residue['C'], residues[index+1]['N']]
        for k, atoms in enumerate(angle_atoms):
            if atoms is not None:
                angle = float(calc_dihedral(*(atom.get_vector() for atom in atoms)))
                if math.isfinite(angle):
                    geom[i, 2*k:2*k+2] = [math.sin(angle), math.cos(angle)]
                    geom[i, 6+k] = 1
    if not valid.any() or not geom[:, 20].any():
        raise ValueError(f'{pdb}: no valid coordinates or DSSP results')
    ids = np.flatnonzero(valid)
    pairs = sorted(cKDTree(coordinates[ids]).query_pairs(radius))
    if pairs:
        undirected = ids[np.asarray(pairs, dtype=np.int64)].T
        edges = np.concatenate((undirected, undirected[::-1]), axis=1).copy()
    else:
        edges = np.empty((2, 0), dtype=np.int64)
    geom[:, 18] = np.log1p(np.bincount(edges[0], minlength=length))
    geom[~valid] = 0
    return dict(geometry=torch.from_numpy(geom), edge_index=torch.from_numpy(edges),
                structure_mask=torch.from_numpy(valid), residue_mapping=residue_map,
                chain=chain_id)


class ESMExtractor:
    def __init__(self, weights, device, window=1022, overlap=128):
        import esm
        if not 0 <= overlap < window <= 1022:
            raise ValueError('Require 0 <= overlap < window <= 1022')
        # Explicit local trusted weights; bypass contact-regression downloads.
        payload = torch.load(weights, map_location='cpu', weights_only=False)
        self.model, alphabet = esm.pretrained.load_model_and_alphabet_core(
            'esm2_t33_650M_UR50D', payload, regression_data=None)
        if self.model.embed_dim != 1280 or self.model.num_layers != 33:
            raise ValueError('Expected esm2_t33_650M_UR50D checkpoint')
        self.model.eval().to(device)
        self.convert = alphabet.get_batch_converter()
        self.device, self.window, self.overlap = device, window, overlap

    @torch.inference_mode()
    def __call__(self, sequence):
        result = torch.zeros(len(sequence), 1280)
        counts = torch.zeros(len(sequence), 1)
        for start in range(0, len(sequence), self.window-self.overlap):
            fragment = sequence[start:start+self.window]
            _, _, tokens = self.convert([('protein', fragment)])
            output = self.model(tokens.to(self.device), repr_layers=[33], return_contacts=False)
            embedding = output['representations'][33][0, 1:len(fragment)+1].float().cpu()
            result[start:start+len(fragment)] += embedding
            counts[start:start+len(fragment)] += 1
            if start + len(fragment) == len(sequence):
                break
        result /= counts
        if not torch.isfinite(result).all():
            raise ValueError('ESM2 produced non-finite features')
        return result
