import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from pipeline import load_data,clean_data,PIXELS,validate_pixels,image_pixels,scale_pixels
from predict import predict
ROOT=Path(__file__).resolve().parents[1]
class TestDigits(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.raw=load_data(); cls.cleaned,cls.log=clean_data(cls.raw)
    def test_dataset(self): self.assertEqual(self.raw.shape,(1797,65)); self.assertEqual(set(self.raw.digit),set(range(10)))
    def test_missing_column(self):
        with self.assertRaises(ValueError): clean_data(self.raw.drop(columns='digit'))
    def test_invalid(self):
        df=self.raw.iloc[:5].copy(); df.loc[0,PIXELS[0]]=np.nan; df.loc[1,PIXELS[1]]=17; df.loc[2,'digit']=11
        self.assertEqual(clean_data(df)[1]['invalid_removed'],3)
    def test_duplicates(self): self.assertEqual(clean_data(pd.concat([self.raw,self.raw.iloc[:1]]))[1]['duplicates_removed'],1)
    def test_conflict(self):
        df=self.raw.iloc[:1].copy(); df['digit']=9 if df.digit.iloc[0]!=9 else 0
        self.assertEqual(clean_data(pd.concat([self.raw,df]))[1]['conflicting_removed'],2)
    def test_scaling(self): np.testing.assert_array_equal(scale_pixels([0,8,16]),[0,.5,1])
    def test_invalid_pixels(self):
        for value in [np.zeros(64),np.ones(63),np.full(64,np.nan),np.arange(64)]:
            with self.assertRaises(ValueError): validate_pixels(value)
    def test_missing_image(self):
        with self.assertRaises(FileNotFoundError): image_pixels(ROOT/'absent.png')
    def test_sample_inference(self):
        pred=predict(ROOT/'data/sample_digit.png',ROOT/'outputs/digit_model.joblib'); self.assertIn(pred,range(10)); self.assertEqual(pred,int(pd.read_csv(ROOT/'outputs/test_predictions.csv').predicted.iloc[0]))
    def test_split_disjoint(self):
        s=pd.read_csv(ROOT/'outputs/splits.csv'); self.assertEqual(len(s),len(self.cleaned)); self.assertTrue(s.row_index.is_unique)
    def test_saved_predictions(self):
        p=pd.read_csv(ROOT/'outputs/test_predictions.csv'); m=joblib.load(ROOT/'outputs/digit_model.joblib'); np.testing.assert_array_equal(m.predict(self.cleaned.loc[p.row_index,PIXELS]),p.predicted)
if __name__=='__main__': unittest.main()
