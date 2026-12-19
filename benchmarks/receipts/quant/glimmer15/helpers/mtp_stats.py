import re, sys
tok = cyc = acc = drafted = n = 0
for line in open(sys.argv[1]):
    m = re.search(r"MTP\[\d+\] finish=\w+ tokens=(\d+) cycles=(\d+) tok/cycle=[\d.]+ accept=(\d+)/(\d+)", line)
    if m:
        n += 1; tok += int(m[1]); cyc += int(m[2]); acc += int(m[3]); drafted += int(m[4])
print(f"requests {n} tokens {tok} cycles {cyc} tok/cycle {tok / cyc:.2f} verified-draft acceptance {100 * acc / drafted:.1f}%" if cyc else "no speculation")
