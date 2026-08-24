# TKG query structures (for quadruples with time)
# Format: each 'r' is followed by 't' immediately, negation 'n' does not consume data
# e.g., 2p: e(r,t,r,t), pni: e(r,t,r,t,n), pin: e(r,t,r,t), e(r,t,n)
# # query_name_dict = {
#     ('e',('r',)): '1p',
#     ('e', ('r', 'r')): '2p',
#     ('e', ('r', 'r', 'r')): '3p',
#     (('e', ('r',)), ('e', ('r',))): '2i',
#     (('e', ('r',)), ('e', ('r',)), ('e', ('r',))): '3i',
#     ((('e', ('r',)), ('e', ('r',))), ('r',)): 'ip',
#     (('e', ('r', 'r')), ('e', ('r',))): 'pi',
#     (('e', ('r',)), ('e', ('r', 'n'))): '2in',
#     (('e', ('r',)), ('e', ('r',)), ('e', ('r', 'n'))): '3in',
#     ((('e', ('r',)), ('e', ('r', 'n'))), ('r',)): 'inp',
#     (('e', ('r', 'r')), ('e', ('r', 'n'))): 'pin',
#     (('e', ('r', 'r', 'n')), ('e', ('r',))): 'pni',
#     (('e', ('r',)), ('e', ('r',)), ('u',)): '2u-DNF',
#     ((('e', ('r',)), ('e', ('r',)), ('u',)), ('r',)): 'up-DNF',
#     ((('e', ('r', 'n')), ('e', ('r', 'n'))), ('n',)): '2u-DM',
#     ((('e', ('r', 'n')), ('e', ('r', 'n'))), ('n', 'r')): 'up-DM'
# }

query_name_dict = {
    # Basic path queries: e(r,t), e(r,t,r,t), e(r,t,r,t,r,t)
    ('e', ('r', 't')): '1p',
    ('e', ('r', 't', 'r', 't')): '2p',
    ('e', ('r', 't', 'r', 't', 'r', 't')): '3p',
    
    # Intersection queries: each branch is e(r,t)
    (('e', ('r', 't')), ('e', ('r', 't'))): '2i',
    (('e', ('r', 't')), ('e', ('r', 't')), ('e', ('r', 't'))): '3i',
    
    # With negation: n does not consume data, but each r must be followed by t
    (('e', ('r', 't')), ('e', ('r', 't', 'n'))): '2in',
    (('e', ('r', 't')), ('e', ('r', 't')), ('e', ('r', 't', 'n'))): '3in',
    ((('e', ('r', 't')), ('e', ('r', 't', 'n'))), ('r', 't')): 'inp',
    (('e', ('r', 't', 'r', 't')), ('e', ('r', 't', 'n'))): 'pin',
    (('e', ('r', 't', 'r', 't', 'n')), ('e', ('r', 't'))): 'pni',
    
    # Other complex queries
    ((('e', ('r', 't')), ('e', ('r', 't'))), ('r', 't')): 'ip',
    (('e', ('r', 't', 'r', 't')), ('e', ('r', 't'))): 'pi',
    
    # Union queries: (branch1, branch2, union_op)
    (('e', ('r', 't')), ('e', ('r', 't')), ('u',)): '2u-DNF',
    ((('e', ('r', 't')), ('e', ('r', 't')), ('u',)), ('r', 't')): 'up-DNF',
}

query_structure_list = list(query_name_dict.keys())
query_structure2idx = {s: i for i, s in enumerate(query_structure_list)}
