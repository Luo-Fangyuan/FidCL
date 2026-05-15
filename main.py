from SELFRec import SELFRec
from util.conf import ModelConf
import time
import argparse
import os

os.environ['CUDA_VISIBLE_DEVICES'] = '1'


def print_models(title, models):
    print(f"{'=' * 80}\n{title}\n{'-' * 80}")
    for category, model_list in models.items():
        print(f"{category}:\n   {'   '.join(model_list)}\n{'-' * 80}")

if __name__ == '__main__':
    models = {
        'Graph-Based Baseline Models': ['FidCL'],
        'Self-Supervised Graph-Based Models': ['SGL', 'SimGCL', 'DebiasSimGCL', 'SEPT', 'MHCN', 'BUIR', 'SelfCF', 'SSL4Rec', 'XSimGCL', 'NCL', 'MixGCF'],
        'Sequential Baseline Models': ['SASRec'],
        'Self-Supervised Sequential Models': ['CL4SRec', 'BERT4Rec']
    }

    print('=' * 80)
    print('   SELFRec: A library for self-supervised recommendation.   ')
    print_models("Available Models", models)

    parser = argparse.ArgumentParser(description='Parameter settings')
    parser.add_argument('--model', nargs='?', default='FidCL', help='model name.')
    args = parser.parse_args()

    model = args.model
    print("model is {}".format(model))

    s = time.time()
    all_models = sum(models.values(), [])
    if model in all_models:
        conf = ModelConf(f'./conf/{model}.yaml')
        rec = SELFRec(conf)
        rec.execute()
        e = time.time()
        print(f"Running time: {e - s:.2f} s")
    else:
        print('Wrong model name!')
        exit(-1)
