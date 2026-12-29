"""Score additional T4 ablations with the same controls as the detail trial."""
import argparse
import json

from score_detail_trial import ROOT, contrast, measure


def score(name):
    directory = ROOT / 'results' / name
    refs = ROOT / 'results/focal_trial'
    report = json.loads((directory / 'fit.json').read_text())
    setup = json.loads((refs / 'diagnosis.json').read_text())
    for case in ('box', 'flower'):
        methods = list(report[case])
        metrics = measure(directory/case, refs/case/'refs', ids=setup[case]['reserved'], methods=methods)
        for method in methods:
            metrics[method]['mean']['contrast_ratio'] = contrast(
                directory/case/method, refs/case/'refs', metrics[method]['per_view'])
            report[case][method]['metrics'] = metrics[method]
            print(case, method, metrics[method]['mean'])
    (ROOT/'evidence'/(name+'.json')).write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trial', choices=('visibility', 'optical', 'registration', 'bands', 'envelope'))
    score(parser.parse_args().trial)
