# -*- coding: utf-8 -*-
# coding=utf8

import time
import jieba
import numpy

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.pipeline import Pipeline
from sklearn import metrics
from sklearn.externals import joblib


#AdaBoost 算法训练
# 首先，指定一个带有标签的短信文件路径，train_file。这个文件包含了训练数据，每一行都是一个短信文本及其对应的标签。
#
# cut_save() 函数用于对训练数据进行分词并保存到一个新文件中。它打开训练文件，逐行读取数据，对每一行进行处理。如果行的长度小于3，说明数据格式不正确，将被忽略。然后，将每一行按制表符分隔为标签和内容，并使用 jieba 库对内容进行分词。最后，将标签和分词后的内容以制表符分隔的形式写入到新文件 'cut.txt' 中。
#
# load() 函数用于加载经过分词处理后的文本数据。它打开 'cut.txt' 文件，逐行读取数据。然后，将每一行按制表符分隔为标签和内容，并分别添加到 X 和 Y 列表中。最后，返回 X 和 Y。
#
# 接下来是文本分类模型的构建和训练部分。使用 Pipeline 构建一个机器学习流水线，包含以下几个步骤：
#
# TfidfVectorizer()：将文本数据转换为 TF-IDF 特征向量表示。
# SelectKBest(chi2, k=1000)：使用卡方检验选择前 1000 个最具相关性的特征。
# AdaBoostClassifier(n_estimators=300)：使用 AdaBoost 算法构建一个包含 300 个弱分类器的集成分类器。
# 通过调用 load() 函数加载分词后的文本数据，获取 X 和 Y。
#
# 输出 X 和 Y 的长度，即训练数据的样本数量。
#
# 开始训练分类器模型。使用 fit() 方法将 X 和 Y 作为输入进行训练，并指定训练数据的数量为前 600,000 个样本。
#
# 训练完成后，计算训练过程所花费的时间，并将训练好的模型保存到文件 'adaboost.m' 中，使用 joblib.dump() 方法。
#
# 总结起来，这段代码实现了一个文本分类模型的训练过程，使用了分词、特征提取（TF-IDF）、特征选择（卡方检验）和 AdaBoost 算法。它可以用于对短信文本进行分类，根据给定的标签，预测未知短信的分类类别。
train_file = '带标签短信.txt'


def cut_save():
    with open(train_file, encoding='utf-8') as f, open('cut.txt', 'w', encoding='utf-8') as fw:
        for line in f:
            if len(line) < 3:
                continue
            data = line.strip().split('\t')
            if len(data) < 2:
                continue
            # label, content = line.strip().split('\t')
            label, content = data
            wc = ' '.join(jieba.cut(content))
            fw.write(label + '\t' + wc + '\n')


def load():
    X = []
    Y = []
    with open('cut.txt', encoding='utf-8') as f:
        for line in f:
            label, content = line.strip().split('\t')
            X.append(content)
            Y.append(label)
    return X, Y


clf = Pipeline([('vect', TfidfVectorizer()),
                ('chi2', SelectKBest(chi2, k=1000)),
                ('clf', AdaBoostClassifier(n_estimators=300)),
                ])

# cut_save()

X, Y = load()
print(len(X), len(Y))

t1 = time.time()
clf = clf.fit(X[:600000], Y[:600000])

t2 = time.time()
joblib.dump(clf, 'adaboost.m')
print(t2 - t1)

# def get_report(clf, data, target):
#     predicted = clf.predict(data)
#     print(metrics.classification_report(target, predicted, target_names=['0', '1']))
#     print(numpy.mean(predicted == target))
#     print(metrics.confusion_matrix(target, predicted))
#
#
# get_report(clf, X[:600000], Y[:600000])
#
# t3 = time.time()
# get_report(clf, X[600000:], Y[600000:])
# t4 = time.time()

# print('Training time: ', t2 - t1, ' s')
# print('Test time: ', t4 - t3, ' s')

# clf.fit(X, Y)
# joblib.dump(clf, 'adaboost.m')

# from sklearn.cross_validation import cross_val_score, KFold
# from scipy.stats import sem

# def evaluate_cross_validation(clf, X, y, K):
#     # create a k-fold croos validation iterator of k=5 folds
#     cv = KFold(len(y), K, shuffle=True, random_state=0)
#     # by default the score used is the one returned by score method of the estimator (accuracy)
#     scores = cross_val_score(clf, X, y, cv=cv)
#     print scores
#     print ("Mean score: {0:.3f} (+/-{1:.3f})").format(
#         numpy.mean(scores), sem(scores))

# clf = Pipeline([('vect', TfidfVectorizer()),
#                 ('chi2', SelectKBest(chi2, k=1000)),
#                 ('clf', AdaBoostClassifier(n_estimators=300)),
# ])
# evaluate_cross_validation(clf, X, Y, 5)
