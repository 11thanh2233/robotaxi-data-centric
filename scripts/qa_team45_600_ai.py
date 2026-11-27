"""Compatibility CLI for read-only Team 45 candidate QA, without inference."""
from pathlib import Path
import argparse
from robotaxi_data.geometry import parse_polygon
from audit_final_candidates import run


def validate_line(line):
    cls, _, issue = parse_polygon(line)
    return (None, 'polygon_tu_cat') if 'self_intersection' in issue else (cls, issue or None)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('D:/gan_nhan_tong/gan_nhan_tong'))
    p.add_argument('--drafts',type=Path,default=Path('data/review/team45_600_ai'))
    p.add_argument('--candidate',type=Path,default=Path('data/review/team45_600_candidate_v4'))
    p.add_argument('--out',type=Path,default=Path('data/review/final_audit'))
    a=p.parse_args();run(a.source,a.drafts,a.candidate,a.out)
    return 0

if __name__=='__main__':raise SystemExit(main())
