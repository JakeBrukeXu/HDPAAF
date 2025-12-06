import numpy as np
import datetime
import os
import csv
import h5py
import copy
import os.path as osp
# from train_confusion import *
from train_MM_V2 import *
from utils_MM_V2 import Averager, ensure_path
from sklearn.model_selection import KFold
import pickle

ROOT = os.getcwd()


class CrossValidation:
    def __init__(self, args):
        self.args = args
        self.data = None
        self.label = None
        self.model = None
        # Log the results per subject
        result_path = osp.join(args.save_path, 'result')
        ensure_path(result_path)
        self.text_file = osp.join(result_path,
                                  "{}_results_{}_{}.txt".format(args.modality,args.dataset, args.model))
        file = open(self.text_file, 'a')
        file.write("\n" + str(datetime.datetime.now()) +
                   "\nTrain:Parameter setting for " + str(args.model) + ' on ' + str(args.dataset) +
                   "\n1)class:" + str(args.label_type) +
                   "\n2)segment:" + str(args.segment) +
                   "\n3)learning_rate:" + str(args.learning_rate) +
                   "\n4)max_epoch:" + str(args.max_epoch) +
                   "\n5)LDS:" + str(args.LDS) +
                   "\n6)batch_size:" + str(args.batch_size) +
                   "\n7)model_name:" + str(args.model) +
                   "\n9)Label Smoothing:" + str(args.LS) +
                   "\n11)num-class:" + str(args.num_class) +
                   "\n#############################################" +
                   "\n***Modality:" + str(args.modality) + '\n')
        file.close()

    def load_per_subject(self, sub):
        """
        load data for sub
        :param sub: which subject's data to load
        :return: data and label
        """
        save_path = os.getcwd()
        sub_code = 'sub' + str(sub) + '.hdf'
        if self.args.LDS:
            path = osp.join('./DES_{}'.format(self.args.label_type), sub_code)

        print(path)
        dataset = h5py.File(path, 'r')

        data = np.array(dataset['data'])
        label = np.array(dataset['label'])

        print('>>> Data:{} Label:{}'.format(data.shape, label.shape))
        return data, label

    def prepare_data(self, idx_train, idx_test, data, label):
        """
        1. get training and testing data according to the index
        2. numpy.array-->torch.tensor
        :param idx_train: index of training data
        :param idx_test: index of testing data
        :param data: (segments, 1, channel, data)
        :param label: (segments,)
        :return: data and label
        """
        data_train = data[idx_train]
        label_train = label[idx_train]
        data_test = data[idx_test]
        label_test = label[idx_test]

        if self.args.dataset == 'PhyMER' or 'Dreamer':
            """
            For DEAP we want to do trial-wise 10-fold, so the idx_train/idx_test is for
            trials.
            data: (trial, segment, 1, chan, datapoint)
            To use the normalization function, we should change the dimension from
            (trial, segment, 1, chan, datapoint) to (trial*segments, 1, chan, datapoint)
            """
            data_train = np.concatenate(data_train, axis=0)
            label_train = np.concatenate(label_train, axis=0)
            if len(data_test.shape) > 4:
                """
                When leave one trial out is conducted, the test data will be (segments, 1, chan, datapoint), hence,
                no need to concatenate the first dimension to get trial*segments
                """
                data_test = np.concatenate(data_test, axis=0)
                label_test = np.concatenate(label_test, axis=0)


        if self.args.Normalization:
            data_train, data_test = self.normalize(train=data_train, test=data_test)
        # Prepare the data format for training the model using PyTorch
        data_train = torch.from_numpy(data_train).float()
        label_train = torch.from_numpy(label_train).long()

        data_test = torch.from_numpy(data_test).float()
        label_test = torch.from_numpy(label_test).long()
        print('>>> train_data:{}'.format(data_train.shape))
        print('>>> test_data:{}'.format(data_test.shape))

        return data_train, label_train, data_test, label_test

    def normalize(self, train, test):
        """
        this function do standard normalization for EEG channel by channel
        :param train: training data (sample, 1, chan, datapoint)
        :param test: testing data (sample, 1, chan, datapoint)
        :return: normalized training and testing data
        """
        # data: sample x 1 x channel x data
        for channel in range(train.shape[2]):
            mean = np.mean(train[:, :, channel, :])
            std = np.std(train[:, :, channel, :])
            train[:, :, channel, :] = (train[:, :, channel, :] - mean) / std
            test[:, :, channel, :] = (test[:, :, channel, :] - mean) / std
        return train, test

    def split_balance_class(self, data, label, train_rate, random):
        """
        Get the validation set using the same percentage of the two classe samples
        :param data: training data (segment, 1, channel, data)
        :param label: (segments,)
        :param train_rate: the percentage of trianing data
        :param random: bool, whether to shuffle the training data before get the validation data
        :return: data_trian, label_train, and data_val, label_val
        """
        # Data dimension: segment x 1 x channel x data
        # Label dimension: segment x 1
        np.random.seed(0)
        # data : segments x 1 x channel x data
        # label : segments

        index_0 = np.where(label == 0)[0]
        index_1 = np.where(label == 1)[0]

        # for class 0
        index_random_0 = copy.deepcopy(index_0)

        # for class 1
        index_random_1 = copy.deepcopy(index_1)

        if random == True:
            np.random.shuffle(index_random_0)
            np.random.shuffle(index_random_1)

        index_train = np.concatenate((index_random_0[:int(len(index_random_0) * train_rate)],
                                      index_random_1[:int(len(index_random_1) * train_rate)]),
                                     axis=0)
        index_val = np.concatenate((index_random_0[int(len(index_random_0) * train_rate):],
                                    index_random_1[int(len(index_random_1) * train_rate):]),
                                   axis=0)

        # get validation
        val = data[index_val]
        val_label = label[index_val]

        train = data[index_train]
        train_label = label[index_train]

        return train, train_label, val, val_label


    def n_fold_CV(self, subject=[0], fold=10, shuffle=True):
        """
        this function achieves n-fold cross-validation
        :param subject: how many subject to load
        :param fold: how many fold
        """
        # Train and evaluate the model subject by subject
        all_val_acc = []  # total validation accuracy
        all_val_F1 = []

        for sub in subject:
            sub = sub
            data, label = self.load_per_subject(sub)
            # va_val = Averager()
            # vf_val = Averager()

            val_acc, val_F1= [], []
            kf = KFold(n_splits=fold, shuffle=shuffle)
            for idx_fold, (idx_train, idx_test) in enumerate(kf.split(data)):
                print('Outer loop: {}-fold-CV Fold:{}'.format(fold, idx_fold))
                data_train, label_train, data_test, label_test = self.prepare_data(
                    idx_train=idx_train, idx_test=idx_test, data=data, label=label)


                    # to train new models
                # 测试集变验证集
                acc_val, f1_val = self.first_stage(data_train=data_train, label_train=label_train, data_val=data_test ,label_val=label_test ,
                                                   subject=sub, fold=idx_fold)




                ## 追加每一折里面的结果,加入每个被试的结果
                val_acc.append(acc_val)
                val_F1.append(f1_val)

                ## 追加到所有fold的结果
                all_val_acc.append(acc_val)
                all_val_F1.append(f1_val)

            result = '{},{}'.format(np.mean(val_acc), np.mean(val_F1))
            self.log2txt(result)

        mACC_val = np.mean(all_val_acc)
        std_val = np.std(all_val_acc)
        mF1_val = np.mean(all_val_F1)

        # print('Final: test mean ACC:{} std:{}'.format(mACC, std))
        print('Final: val mean ACC:{} std:{}'.format(mACC_val, std_val))
        print('Final: val mean F1:{}'.format(mF1_val))
        results = 'val mAcc={} mF1={} std={}'.format( mACC_val, mF1_val, std_val)
        self.log2txt(results)


    def first_stage(self, data_train, label_train, data_val, label_val, subject, fold):
        """
        this function achieves n-fold-CV to:
            1. select hyper-parameters on training data
            2. get the model for evaluation on testing data
        :param data: (segments, 1, channel, data)
        :param label: (segments,)
        :param subject: which subject the data belongs to
        :param fold: which fold the data belongs to
        :return: mean validation accuracy
        """

        acc_val, F1_val = train(args=self.args,
                                data_train=data_train,
                                label_train=label_train,
                                data_val=data_val,
                                label_val=label_val,
                                subject=subject,
                                fold=fold)

        print('New max ACC model saved, with the val ACC being:{}'.format(acc_val))
        return acc_val, F1_val

    def log2txt(self, content):
        """
        this function log the content to results.txt
        :param content: string, the content to log
        """
        file = open(self.text_file, 'a')
        file.write(str(content) + '\n')
        file.close()

