import sys
p=f"{sys.argv[1]}/tests/test_affine4_integration.py"; s=open(p).read()
i=s.index("def test_many_packed_layers_all_grow_early_in_turn("); blk=s[i:].rstrip("\n"); s=s[:i].rstrip("\n")+"\n"
a=s.index("def test_large_packed_banks_grow_early"); j=s.index("@pytest.mark.parametrize(",a)
s=s[:j]+blk+"\n\n\n"+s[j:]
open(p,"w").write(s)
