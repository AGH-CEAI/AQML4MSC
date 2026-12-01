from aqml4msc.metrics import corrected_ttest_one_tailed

n_train = 230
n_test = 58

res1 = [0.862, 0.914, 0.862, 0.825, 0.807]
res2 = [0.862, 0.879, 0.793, 0.825, 0.825]


t, p = corrected_ttest_one_tailed(
    res1,
    res2,
    n_train=n_train,
    n_test=n_test,
    alternative="greater",
)
print(f"{res1} vs {res2}: t={t:.3f}, p={p:.3f}")
