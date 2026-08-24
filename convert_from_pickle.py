#!/usr/bin/env python3
"""
Convert TFLEX data (from downloaded pickle files) to FuzzQE format.

This script reads from the cache directory of the downloaded TFLEX data
and converts it to FuzzQE format suitable for training.

Usage:
    python convert_from_pickle.py --dataset ICEWS14 --input_dir ./data --output_dir ./KG_data
"""

import argparse
import pickle
import os
import sys
import gc
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Set, Tuple, Any


# Mapping from TFLEX query names to FuzzQE query names
# Train set (10 types): 1p/2p/3p/2i/3i/2in/3in/inp/pin/pni
# Test set (14 types): additionally ip/pi/2u/up
QUERY_NAME_MAPPING = {
    # Entity-only queries - Train set (10 types)
    'Pe': '1p',
    'Pe2': '2p',
    'Pe3': '3p',
    'e2i': '2i',
    'e3i': '3i',
    'e2i_N': '2in',
    'e3i_N': '3in',
    'Pe_e2i_Pe_NPe': 'inp',
    'e2i_PeN': 'pin',
    'e2i_NPe': 'pni',

    # Entity-only queries - Test only (4 additional types: ip/pi/2u/up)
    'e2i_Pe': 'pi',
    'Pe_e2i': 'ip',
    'e2u': '2u-DNF',
    'Pe_e2u': 'up-DNF',
}

# FuzzQE query structure definitions for TKG (quadruple format)
# Each 'r' is followed by 't' immediately
QUERY_STRUCTURE_DICT = {
    '1p': ('e', ('r', 't')),
    '2p': ('e', ('r', 't', 'r', 't')),
    '3p': ('e', ('r', 't', 'r', 't', 'r', 't')),
    '2i': (('e', ('r', 't')), ('e', ('r', 't'))),
    '3i': (('e', ('r', 't')), ('e', ('r', 't')), ('e', ('r', 't'))),
    'ip': ((('e', ('r', 't')), ('e', ('r', 't'))), ('r', 't')),
    'pi': (('e', ('r', 't', 'r', 't')), ('e', ('r', 't'))),
    '2in': (('e', ('r', 't')), ('e', ('r', 't', 'n'))),
    '3in': (('e', ('r', 't')), ('e', ('r', 't')), ('e', ('r', 't', 'n'))),
    'inp': ((('e', ('r', 't')), ('e', ('r', 't', 'n'))), ('r', 't')),
    'pin': (('e', ('r', 't', 'r', 't')), ('e', ('r', 't', 'n'))),
    'pni': (('e', ('r', 't', 'r', 't', 'n')), ('e', ('r', 't'))),
    '2u-DNF': (('e', ('r', 't')), ('e', ('r', 't')), ('u',)),
    'up-DNF': (((('e', ('r', 't')), ('e', ('r', 't'))), ('u',)), ('r', 't')),
}

QUERY_STRUCTURE_TO_IDX = {s: i for i, s in enumerate(QUERY_STRUCTURE_DICT.keys())}


def extract_entity_relation_from_pe(query: List[int]) -> List[int]:
    """Extract [entity, relation, timestamp] from Pe query [entity, relation, timestamp]"""
    return [query[0], query[1], query[2]]


def extract_entity_relation_from_pe2(query: List[int]) -> List[int]:
    """Extract [entity, r1, t1, r2, t2] from Pe2 query [entity, r1, t1, r2, t2]"""
    return [query[0], query[1], query[2], query[3], query[4]]


def extract_entity_relation_from_pe3(query: List[int]) -> List[int]:
    """Extract [entity, r1, t1, r2, t2, r3, t3] from Pe3 query [entity, r1, t1, r2, t2, r3, t3]"""
    return [query[0], query[1], query[2], query[3], query[4], query[5], query[6]]


def extract_entity_relation_from_e2i(query: List[int]) -> List[int]:
    """Extract [e1, r1, t1, e2, r2, t2] from e2i query [e1, r1, t1, e2, r2, t2]"""
    return [query[0], query[1], query[2], query[3], query[4], query[5]]


def extract_entity_relation_from_e3i(query: List[int]) -> List[int]:
    """Extract [e1, r1, t1, e2, r2, t2, e3, r3, t3] from e3i query"""
    return [query[0], query[1], query[2], query[3], query[4], query[5], query[6], query[7], query[8]]


def extract_entity_relation_from_e2i_n(query: List[int]) -> List[int]:
    """Extract [e1, r1, t1, e2, r2, t2, -2] from e2i_N query (negation marker at end)"""
    return [query[0], query[1], query[2], query[3], query[4], query[5], -2]


def extract_entity_relation_from_e3i_n(query: List[int]) -> List[int]:
    """Extract [e1, r1, t1, e2, r2, t2, e3, r3, t3, -2] from e3i_N query (negation marker at end)"""
    return [query[0], query[1], query[2], query[3], query[4], query[5], query[6], query[7], query[8], -2]


def extract_entity_relation_from_pe_e2i_pe_npe(query: List[int]) -> List[int]:
    """Extract [e1, r1, t1, e2, r2, t2, -2, r3, t3] from Pe_e2i_Pe_NPe query (negation marker in middle)"""
    return [query[0], query[1], query[2], query[3], query[4], query[5], -2, query[6], query[7]]


def extract_entity_relation_from_e2i_pen(query: List[int]) -> List[int]:
    """Extract [e1, r1, t1, r2, t2, e2, r3, t3, -2] from e2i_PeN query (negation marker at end)"""
    return [query[0], query[1], query[2], query[3], query[4], query[5], query[6], query[7], -2]


def extract_entity_relation_from_e2i_npe(query: List[int]) -> List[int]:
    """Extract [e1, r1, t1, r2, t2, -2, e2, r3, t3] from e2i_NPe query (negation marker in middle)"""
    return [query[0], query[1], query[2], query[3], query[4], -2, query[5], query[6], query[7]]


def extract_entity_relation_from_e2i_pe(query: List[int]) -> List[int]:
    """Extract [e1, r1, t1, r2, t2, e2, r3, t3] from e2i_Pe query"""
    return [query[0], query[1], query[2], query[3], query[4], query[5], query[6], query[7]]


def extract_entity_relation_from_pe_e2i(query: List[int]) -> List[int]:
    """Extract [e1, r1, t1, e2, r2, t2, r3, t3] from Pe_e2i query"""
    return [query[0], query[1], query[2], query[3], query[4], query[5], query[6], query[7]]


def extract_entity_relation_from_e2u(query: List[int]) -> List[int]:
    """Extract [e1, r1, t1, e2, r2, t2, -2] from e2u query (union marker at end)"""
    return [query[0], query[1], query[2], query[3], query[4], query[5], -2]


def extract_entity_relation_from_pe_e2u(query: List[int]) -> List[int]:
    """Extract [e1, r1, t1, e2, r2, t2, -2, r3, t3] from Pe_e2u query (union marker in middle)"""
    return [query[0], query[1], query[2], query[3], query[4], query[5], -2, query[6], query[7]]


EXTRACT_FUNCTIONS = {
    'Pe': extract_entity_relation_from_pe,
    'Pe2': extract_entity_relation_from_pe2,
    'Pe3': extract_entity_relation_from_pe3,
    'e2i': extract_entity_relation_from_e2i,
    'e3i': extract_entity_relation_from_e3i,
    'e2i_N': extract_entity_relation_from_e2i_n,
    'e3i_N': extract_entity_relation_from_e3i_n,
    'Pe_e2i_Pe_NPe': extract_entity_relation_from_pe_e2i_pe_npe,
    'e2i_PeN': extract_entity_relation_from_e2i_pen,
    'e2i_NPe': extract_entity_relation_from_e2i_npe,
    'e2i_Pe': extract_entity_relation_from_e2i_pe,
    'Pe_e2i': extract_entity_relation_from_pe_e2i,
    'e2u': extract_entity_relation_from_e2u,
    'Pe_e2u': extract_entity_relation_from_pe_e2u,
}

# Expected args patterns for each TFLEX query type (from raw data inspection)
# Used to verify that a combined file matches the requested query type
EXPECTED_ARGS = {
    'Pe': ['e1', 'r1', 't1'],
    'Pe2': ['e1', 'r1', 't1', 'r2', 't2'],
    'Pe3': ['e1', 'r1', 't1', 'r2', 't2', 'r3', 't3'],
    'e2i': ['e1', 'r1', 't1', 'e2', 'r2', 't2'],
    'e3i': ['e1', 'r1', 't1', 'e2', 'r2', 't2', 'e3', 'r3', 't3'],
    'e2i_N': ['e1', 'r1', 't1', 'e2', 'r2', 't2'],
    'e3i_N': ['e1', 'r1', 't1', 'e2', 'r2', 't2', 'e3', 'r3', 't3'],
    'Pe_e2i_Pe_NPe': ['e1', 'r1', 't1', 'e2', 'r2', 't2', 'r3', 't3'],
    'e2i_PeN': ['e1', 'r1', 't1', 'r2', 't2', 'e2', 'r3', 't3'],
    'e2i_NPe': ['e1', 'r1', 't1', 'r2', 't2', 'e2', 'r3', 't3'],
    'e2i_Pe': ['e1', 'r1', 't1', 'r2', 't2', 'e2', 'r3', 't3'],
    'Pe_e2i': ['e1', 'r1', 't1', 'e2', 'r2', 't2', 'r3', 't3'],
    'e2u': ['e1', 'r1', 't1', 'e2', 'r2', 't2'],
    'Pe_e2u': ['e1', 'r1', 't1', 'e2', 'r2', 't2', 'r3', 't3'],
}


def load_queries_from_pickle(pickle_path: str, query_type: str = None) -> List[Tuple[List[int], Set[int]]]:
    """Load queries from a pickle file. Returns list of (query, answer_set) tuples.

    The pickle file can be in one of two formats:
    1. A dict with 'queries_answers' key containing the list of (query, answer_set)
    2. A list of (query, answer_set) tuples directly

    If query_type is specified, validates that the file's args match the expected
    pattern for that query type. This prevents loading a combined file (e.g.
    train_queries_answers.pkl which contains only Pe queries) as a different type.
    """
    with open(pickle_path, 'rb') as f:
        data = pickle.load(f)

    if isinstance(data, dict):
        if 'queries_answers' in data:
            # Validate args if query_type is specified
            if query_type and query_type in EXPECTED_ARGS:
                file_args = data.get('args', [])
                expected_args = EXPECTED_ARGS[query_type]
                if file_args != expected_args:
                    # This file's args don't match the requested query type
                    return []
            return data['queries_answers']
        elif 'args' in data:
            # This is metadata without queries_answers
            return []
        else:
            # Data is organized by query type as keys
            if query_type and query_type in data:
                value = data[query_type]
                if isinstance(value, dict) and 'queries_answers' in value:
                    return value['queries_answers']
                elif isinstance(value, list):
                    return value
            return []
    return data


def get_query_files(cache_dir: str, split: str, query_type: str) -> str:
    """Get the pickle file path for a specific query type and split.

    First tries individual file (e.g. train_Pe_queries_answers.pkl).
    Then tries combined file (e.g. train_queries_answers.pkl), but only
    if the combined file's args match the expected pattern for query_type.
    The args validation is done in load_queries_from_pickle.
    """
    # First try: individual file like train_Pe_queries_answers.pkl
    filename = f"{split}_{query_type}_queries_answers.pkl"
    path = os.path.join(cache_dir, filename)
    if os.path.exists(path):
        return path

    # Second try: combined file like train_queries_answers.pkl
    # The args validation in load_queries_from_pickle will filter mismatches
    combined_filename = f"{split}_queries_answers.pkl"
    combined_path = os.path.join(cache_dir, combined_filename)
    if os.path.exists(combined_path):
        return combined_path

    return None


def convert_dataset(input_dir: str, output_dir: str, dataset_name: str):
    """
    Convert a TFLEX dataset to FuzzQE format.
    
    Args:
        input_dir: Path to the data directory containing cache folder
        output_dir: Path to output directory
        dataset_name: Name of the dataset (e.g., ICEWS14)
    """
    cache_dir = os.path.join(input_dir, dataset_name, 'cache')
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Load metadata
    metadata_path = os.path.join(cache_dir, 'metadata.pkl')
    if os.path.exists(metadata_path):
        with open(metadata_path, 'rb') as f:
            metadata = pickle.load(f)
        print(f"Metadata: {metadata}")
    
    # Load ID mappings (try both naming conventions)
    entity2idx_path = os.path.join(cache_dir, 'entity2idx.pkl')
    idx2entity_path = os.path.join(cache_dir, 'idx2entity.pkl')
    if os.path.exists(entity2idx_path):
        with open(entity2idx_path, 'rb') as f:
            entity2idx = pickle.load(f)
    elif os.path.exists(idx2entity_path):
        with open(idx2entity_path, 'rb') as f:
            idx2ent = pickle.load(f)
            entity2idx = {v: k for k, v in idx2ent.items()}
    else:
        raise FileNotFoundError(f"Neither entity2idx.pkl nor idx2entity.pkl found in {cache_dir}")
    
    relation2idx_path = os.path.join(cache_dir, 'relation2idx.pkl')
    idx2relation_path = os.path.join(cache_dir, 'idx2relation.pkl')
    if os.path.exists(relation2idx_path):
        with open(relation2idx_path, 'rb') as f:
            relation2idx = pickle.load(f)
    elif os.path.exists(idx2relation_path):
        with open(idx2relation_path, 'rb') as f:
            idx2rel = pickle.load(f)
            relation2idx = {v: k for k, v in idx2rel.items()}
    else:
        raise FileNotFoundError(f"Neither relation2idx.pkl nor idx2relation.pkl found in {cache_dir}")
    with open(os.path.join(cache_dir, 'timestamp2idx.pkl'), 'rb') as f:
        timestamp2idx = pickle.load(f)
    
    nentity = len(entity2idx)
    nrelation = len(relation2idx)
    ntimestamp = len(timestamp2idx)
    
    print(f"\nDataset: {dataset_name}")
    print(f"nentity: {nentity}, nrelation: {nrelation}, ntimestamp: {ntimestamp}")
    
    # Entity query types (only these are needed for FuzzQE entity prediction)
    entity_query_types = list(QUERY_NAME_MAPPING.keys())
    
    # Process train, valid, test splits
    for split in ['train', 'valid', 'test']:
        print(f"\nProcessing {split}...")

        # Collect queries by FuzzQE structure
        queries_by_structure = defaultdict(list)
        total_query_types = len(entity_query_types)

        # Cache for combined file to avoid reloading large files
        combined_cache = {}

        for idx, tflex_query_name in enumerate(entity_query_types):
            if idx % 5 == 0:
                print(f"  Progress: {idx}/{total_query_types} query types...")
            pickle_path = get_query_files(cache_dir, split, tflex_query_name)
            if pickle_path is None:
                continue

            # Check if this is the combined file (avoid reloading)
            combined_filename = f"{split}_queries_answers.pkl"
            is_combined = os.path.basename(pickle_path) == combined_filename

            try:
                if is_combined:
                    # Load combined file once and cache it
                    if pickle_path not in combined_cache:
                        print(f"  Loading combined file {os.path.basename(pickle_path)} ...")
                        with open(pickle_path, 'rb') as f:
                            combined_cache[pickle_path] = pickle.load(f)
                    raw = combined_cache[pickle_path]
                    # Combined file is organized by query type:
                    # {'Pe': {'args': [...], 'queries_answers': [...]}, 'Pe2': {...}, ...}
                    # Use pop to free memory after extraction
                    if tflex_query_name in raw:
                        sub_data = raw.pop(tflex_query_name)
                        gc.collect()
                        if isinstance(sub_data, dict) and 'queries_answers' in sub_data:
                            queries = sub_data['queries_answers']
                        else:
                            continue
                    else:
                        continue
                else:
                    queries = load_queries_from_pickle(pickle_path, tflex_query_name)
            except Exception as e:
                print(f"  Error loading {pickle_path}: {e}")
                continue
            
            fuzzqe_name = QUERY_NAME_MAPPING.get(tflex_query_name)
            if fuzzqe_name is None:
                continue
            
            fuzzqe_structure = QUERY_STRUCTURE_DICT.get(fuzzqe_name)
            if fuzzqe_structure is None:
                continue
            
            extract_func = EXTRACT_FUNCTIONS.get(tflex_query_name)
            if extract_func is None:
                print(f"  Warning: No extraction function for {tflex_query_name}")
                continue
            
            converted_count = 0
            for query_item in queries:
                try:
                    # Handle different query formats:
                    # Format 1: (query, answer_set) - train
                    # Format 2: (query, intermediate_set, final_set) - valid/test
                    if len(query_item) == 2:
                        query, answer_set = query_item
                        intermediate_set = None
                    elif len(query_item) == 3:
                        query, intermediate_set, answer_set = query_item
                    else:
                        continue
                    
                    converted_query = tuple(extract_func(query))
                    queries_by_structure[fuzzqe_structure].append((converted_query, answer_set, intermediate_set))
                    converted_count += 1
                except Exception as e:
                    pass
            
            print(f"  {tflex_query_name} -> {fuzzqe_name}: {converted_count} queries")
        
        # Save queries.pkl and answers.pkl
        queries_pkl_path = output_path / f'{split}-queries.pkl'
        
        # Store queries as raw tuples matching answer keys
        # dataloader expects: queries_list = [query_tuple, ...]
        # where query_tuple matches answer dict keys
        queries_raw = {}
        for structure, query_list in queries_by_structure.items():
            queries_raw[structure] = [q for q, a, _ in query_list]
        with open(queries_pkl_path, 'wb') as f:
            pickle.dump(queries_raw, f)
        
        # Create answers dictionary and save
        answers_dict = defaultdict(set)
        intermediate_dict = defaultdict(set)
        for structure, query_list in queries_by_structure.items():
            for query, answer_set, intermediate_set in query_list:
                answers_dict[query] = set(answer_set) if isinstance(answer_set, dict) else answer_set
                if intermediate_set is not None:
                    intermediate_dict[query] = set(intermediate_set) if isinstance(intermediate_set, dict) else intermediate_set
        
        # Only save train-answers.pkl
        if split == 'train':
            answers_pkl_path = output_path / f'{split}-answers.pkl'
            with open(answers_pkl_path, 'wb') as f:
                pickle.dump(dict(answers_dict), f)
        
        # For valid/test, create easy/hard answers using TFLEX's logic:
        # easy = intermediate_set (answers derivable from simpler query structures)
        # hard = final_set - intermediate_set (answers requiring new sub-paths)
        if split in ['valid', 'test']:
            easy_answers = {}
            hard_answers = {}
            for query, answer_set in answers_dict.items():
                intermediate = intermediate_dict.get(query, set())
                # Every query must have both keys; evaluation only scores hard answers
                easy_answers[query] = intermediate
                hard_answers[query] = answer_set - intermediate
            
            easy_path = output_path / f'{split}-easy-answers.pkl'
            hard_path = output_path / f'{split}-hard-answers.pkl'
            with open(easy_path, 'wb') as f:
                pickle.dump(easy_answers, f)
            with open(hard_path, 'wb') as f:
                pickle.dump(hard_answers, f)
            
            print(f"  Easy answers: {len(easy_answers)}, Hard answers: {len(hard_answers)}")
        
        print(f"  Saved {len(queries_by_structure)} query structures")
    
    # Create extended relation mappings with inverse relations
    # Forward relations (0 to nrelation-1): name + '+'
    # Inverse relations (nrelation to 2*nrelation-1): name + '-'
    extended_rel2idx = {}
    extended_idx2rel = {}
    for rel_name, rel_id in relation2idx.items():
        # Forward relation
        forward_name = f"{rel_name}+"
        extended_rel2idx[forward_name] = rel_id
        extended_idx2rel[rel_id] = forward_name
        # Inverse relation
        inverse_name = f"{rel_name}-"
        inverse_id = rel_id + nrelation
        extended_rel2idx[inverse_name] = inverse_id
        extended_idx2rel[inverse_id] = inverse_name
    
    # Save entity/relation ID mappings (forward and reverse) - skip if exists
    for fname, data in [('ent2id.pkl', entity2idx), ('id2ent.pkl', {v: k for k, v in entity2idx.items()}),
                         ('rel2id.pkl', extended_rel2idx), ('id2rel.pkl', extended_idx2rel)]:
        fpath = output_path / fname
        if not fpath.exists():
            with open(fpath, 'wb') as f:
                pickle.dump(data, f)
            print(f"  Saved {fname}")
        else:
            print(f"  {fname} already exists, skipping")
    
    # Update numrelations to include inverse relations
    total_relations = nrelation * 2  # forward + inverse
    print(f"  Total relations (forward + inverse): {total_relations}")

    # Save stats.txt - skip if exists
    stats_path = output_path / 'stats.txt'
    if not stats_path.exists():
        with open(stats_path, 'w') as f:
            f.write(f"numentity: {nentity}\n")
            f.write(f"numrelations: {total_relations}\n")
            f.write(f"numtimestamp: {ntimestamp}\n")
        print("  Saved stats.txt")
    else:
        print("  stats.txt already exists, skipping")
    
    # Extract and save triples
    print("\nExtracting triples...")

    # Try multiple triplet file naming conventions
    triplets_files = {
        'train': ['triplets_ids_train.pkl', 'triplets_train.pkl'],
        'valid': ['triplets_ids_valid.pkl', 'triplets_valid.pkl'],
        'test': ['triplets_ids_test.pkl', 'triplets_test.pkl'],
    }

    for split, filenames in triplets_files.items():
        filepath = None
        for filename in filenames:
            path = os.path.join(cache_dir, filename)
            if os.path.exists(path):
                filepath = path
                break

        txt_path = output_path / f'{split}.txt'

        if filepath is None:
            # Try reading from text file in dataset directory (e.g. GDELT/test, GDELT/valid)
            text_path = os.path.join(input_dir, dataset_name, split)
            if os.path.exists(text_path) and os.path.isfile(text_path):
                if not txt_path.exists():
                    with open(text_path, 'r') as fin, open(txt_path, 'w') as fout:
                        for line in fin:
                            parts = line.strip().split('\t')
                            if len(parts) >= 3:
                                fout.write(f"{parts[0]}\t{parts[1]}\t{parts[2]}\n")
                    count = sum(1 for _ in open(txt_path))
                    print(f"  {split}.txt: {count} triples (from text file)")
                else:
                    print(f"  {split}.txt already exists, skipping")
            else:
                print(f"  {split}.txt: no triplet file found, skipping")
            continue

        if txt_path.exists():
            print(f"  {split}.txt already exists, skipping")
            continue

        with open(filepath, 'rb') as f:
            triplets = pickle.load(f)

        # Write as tab-separated file (s, r, o) - dropping timestamp for FuzzQE compatibility
        with open(txt_path, 'w') as f:
            for triplet in triplets:
                if len(triplet) >= 4:
                    s, r, o, t = triplet[0], triplet[1], triplet[2], triplet[3]
                elif len(triplet) == 3:
                    s, r, o = triplet[0], triplet[1], triplet[2]
                else:
                    continue
                f.write(f"{s}\t{r}\t{o}\n")
        print(f"  {split}.txt: {len(triplets)} triples (from {os.path.basename(filepath)})")
    
    print(f"\nConversion complete! Output saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description='Convert TFLEX pickle data to FuzzQE format')
    parser.add_argument('--dataset', type=str, required=True,
                        choices=['ICEWS14', 'ICEWS05-15', 'GDELT'],
                        help='Dataset name')
    parser.add_argument('--input_dir', type=str, required=True,
                        help='Path to data directory (containing cache folder)')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Path to output directory')
    
    args = parser.parse_args()
    
    convert_dataset(args.input_dir, args.output_dir, args.dataset)


if __name__ == '__main__':
    main()