# -*- coding: utf-8 -*-


import time
import jieba
from sklearn.externals import joblib

class Perceptron(object):
    def __init__(self):
        self.clf = self.loadModel()
        self.algorithm = 'Perceptron'
        self.f1 = 0.98430077
        self.classNum = None
        self.confidence = 1
        self.vectorizer = self.initVectorizer()
        self.is_pipeline = self.check_is_pipeline()

    def cut(self, msg):
        return ' '.join(jieba.cut(msg))

    def initVectorizer(self):
        # 如果是Pipeline模型，不需要单独的vectorizer
        from sklearn.pipeline import Pipeline
        if isinstance(self.clf, Pipeline):
            return None
        try:
            return joblib.load('vectorizer.model')
        except:
            return None

    def loadModel(self):
        return joblib.load('perceptron.model')
    
    def check_is_pipeline(self):
        from sklearn.pipeline import Pipeline
        return isinstance(self.clf, Pipeline)

    def predict(self, msg):
        from sklearn.pipeline import Pipeline
        if isinstance(self.clf, Pipeline):
            # 新模型：Pipeline，直接使用文本
            msg_cut = self.cut(msg)
            self.classNum = self.clf.predict([msg_cut])[0]
            try:
                proba = self.clf.predict_proba([msg_cut])[0]
                self.confidence = float(max(proba))
            except:
                self.confidence = 0.9 if self.classNum == 1 else 0.1
        else:
            # 旧模型：分离的vectorizer和classifier
            msg_cut = self.cut(msg)
            message = [msg_cut]
            if self.vectorizer:
                inputVec = self.vectorizer.transform(message)
                self.classNum = self.clf.predict(inputVec)[0]
            else:
                # 如果没有vectorizer，默认返回0
                self.classNum = 0

def get_result(msg):
    model = Perceptron()
    model.predict(msg)
    confidence = round(model.confidence, 2)  # 保留小数点后两位
    return model.algorithm, model.f1, model.classNum, confidence


if __name__ == '__main__':
    msg = '另为获国家高达xxxx万的补贴'
    t1 = time.time()
    for item in get_result(msg):
        print(item)
    t2 = time.time()
    time_cost = t2 - t1
    print("time cost:{}".format(time_cost))