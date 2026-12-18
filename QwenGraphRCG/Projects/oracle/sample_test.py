from sample_module import Counter, double

c = Counter(3)
assert c.inc(2) == 5
assert double(6) == 12
print("PASS: sample_test")
