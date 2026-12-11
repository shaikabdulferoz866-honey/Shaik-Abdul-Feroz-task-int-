"""Dataset validation and reusable digit preprocessing."""
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.datasets import load_digits
PIXELS=[f'pixel_{i:02d}' for i in range(64)]
LABELS=list(range(10))
def load_data():
    d=load_digits(); df=pd.DataFrame(d.data,columns=PIXELS); df['digit']=d.target; return df

def clean_data(frame):
    cols=PIXELS+['digit']
    if not set(cols).issubset(frame.columns): raise ValueError('Missing required columns')
    df=frame[cols].apply(pd.to_numeric,errors='coerce')
    valid=df[PIXELS].ge(0).all(axis=1)&df[PIXELS].le(16).all(axis=1)&df.digit.isin(LABELS)
    df=df.loc[valid].copy()
    conflicts=df.groupby(PIXELS)['digit'].transform('nunique').gt(1)
    df=df.loc[~conflicts]; duplicates=int(df.duplicated(PIXELS).sum())
    df=df.drop_duplicates(PIXELS).reset_index(drop=True); df['digit']=df.digit.astype(int)
    ink=df[PIXELS].sum(axis=1); q1,q3=ink.quantile([.25,.75]); iqr=q3-q1
    flags=(ink<q1-1.5*iqr)|(ink>q3+1.5*iqr)
    return df,dict(raw_records=len(frame),invalid_removed=int((~valid).sum()),conflicting_removed=int(conflicts.sum()),duplicates_removed=duplicates,cleaned_records=len(df),ink_outliers_retained=int(flags.sum()))

def scale_pixels(x): return np.asarray(x,dtype=float)/16

def validate_pixels(values):
    x=np.asarray(values,dtype=float)
    if x.shape not in [(64,),(8,8)] or not np.isfinite(x).all() or (x<0).any() or (x>16).any(): raise ValueError('Expected 64 finite pixel values in [0,16]')
    if x.max()==x.min(): raise ValueError('Blank or constant image')
    return x.reshape(1,64)

def image_pixels(path,dark_ink=False):
    with Image.open(path) as source: image=source.convert('L')
    if dark_ink: image=ImageOps.invert(image)
    return validate_pixels(np.asarray(image.resize((8,8),Image.Resampling.BOX),dtype=float)/255*16)
