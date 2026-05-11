import numpy as np
import pandas as pd

df = np.load('data/short_term_forecast/m4/test.npz', allow_pickle=True)
print(df)
print(type(df))
print(df.shape)