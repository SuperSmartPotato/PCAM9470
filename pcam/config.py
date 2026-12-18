from itertools import combinations
LETTERS=("A","B","C","D","E")
PAIR_CODES=["".join(sorted(a+b)) for a,b in combinations(LETTERS,2)]
PAIR_TO_ID={code:index for index,code in enumerate(PAIR_CODES)}
L=1500
WN_MIN=400.0
WN_MAX=1800.0
S_RANGE=(0.3,1.5)
ALPHA_RANGE=(0.09,0.91)
SPECTRAL_GAIN_STD=0.06
SPECTRAL_GAIN_SMOOTH=31
NOISE_STD=0.002
