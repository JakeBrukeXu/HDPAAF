from cross_validation_MM import *
import argparse

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    ######## Data ########
    parser.add_argument('--dataset', type=str, default='PhyMER', choices=['Dreamer', 'DEAP'])
    parser.add_argument('--subjects', type=int, default=30)
    parser.add_argument('--num-class', type=int, default=2, choices=[2, 3, 4])
    parser.add_argument('--label-type', type=str, default='V', choices=['A', 'V', 'D'])
    parser.add_argument('--segment', type=int, default=1)##dreamer数据集只能是1s
    parser.add_argument('--Normalization', type=bool, default=False)

    parser.add_argument('--data-format', type=str, default='eeg')
    parser.add_argument('--modality', type=str, default='Multimodal', choices=['EEG', 'ECG', 'Multimodal'])
    parser.add_argument('--LDS', type=bool, default=True)
    ######## Training Process0
    parser.add_argument('--random-seed', type=int, default=2021)
    parser.add_argument('--max-epoch', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--learning-rate', type=float, default=1e-3)
    parser.add_argument('--LS', type=bool, default=True, help="Label smoothing")
    parser.add_argument('--LS-rate', type=float, default=0.1)

    parser.add_argument('--save-path', default='./save_MM/')
    parser.add_argument('--gpu', default='0')
    ######## Model Parameters ########
    parser.add_argument('--model', type=str, default='HDPAAF')


    ######## Reproduce the result using the saved model ######
    parser.add_argument('--reproduce', action='store_true')
    args = parser.parse_args()
    sub_to_run = np.arange(args.subjects)
    cv = CrossValidation(args)
    seed_all(args.random_seed)
    cv.n_fold_CV(subject=sub_to_run)
