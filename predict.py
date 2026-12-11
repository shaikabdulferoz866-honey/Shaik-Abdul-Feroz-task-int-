"""Predict a single tightly cropped grayscale digit from a local image."""
import argparse
from pathlib import Path
import joblib
from pipeline import image_pixels

def predict(path,model_path,dark_ink=False):
    x=image_pixels(path,dark_ink)
    model=joblib.load(model_path)
    return int(model.predict(x)[0])

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image',required=True)
    parser.add_argument('--model',default=str(Path(__file__).resolve().parent/'outputs/digit_model.joblib'))
    parser.add_argument('--dark-ink',action='store_true',help='Invert a dark digit on light paper')
    args=parser.parse_args()
    try: print('Predicted digit:',predict(args.image,args.model,args.dark_ink))
    except (ValueError,OSError) as exc: parser.exit(2,f'Error: {exc}\n')
