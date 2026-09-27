"""Import verified masks from an existing local capture reconstruction output."""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from veriview3d.mask_review import MaskReviews
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--capture',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--review-root',type=Path,default=ROOT/'data/mask_reviews');a=p.parse_args()
    r=MaskReviews(a.review_root).create(a.capture,a.output)
    print('http://127.0.0.1:8000/mask-review/?review='+r['review_id'])
