# -*- coding: utf-8 -*-
import jieba

from sklearn.externals import joblib
# Adaboost的算法思路如下：
#
# 初始化训练数据的权重，使得每个样本的权重相等。
# 对于每个迭代轮次（即每个弱分类器）：
# a. 根据当前样本权重训练一个弱分类器，该分类器在当前样本权重下尽力减小错误率。
# b. 计算弱分类器在训练数据上的误差率。
# c. 根据误差率计算该弱分类器的权重，误差率越低的分类器权重越高。
# d. 更新样本的权重，增加被错误分类的样本的权重，减少被正确分类的样本的权重。
# 组合所有弱分类器，得到一个强分类器，其中每个弱分类器的权重由其在训练过程中的准确率决定。

class Adaboost(object):
	def __init__(self):
		self.clf = self.load()
		self.algorithm = 'Adaboost'
		self.f1 = 0.990925
		self.className = None
		self.confidence = 1

	def cut(self, msg):
		return ' '.join(jieba.cut(msg))

	def load(self):
		return joblib.load('adaboost.m')

	def predict(self, msg):
		msg_c = self.cut(msg)
		self.className = self.clf.predict([msg])[0]
		return self.className
	

def get_result(msg):
	model = Adaboost()
	model.predict(msg)
	confidence = round(model.confidence, 2)  # 保留小数点后两位
	return model.algorithm, model.f1, model.className, confidence


if __name__ == '__main__':
	print(get_result('您好！我是福州融汇温泉城的高级置业顾问  彭磊，近期我们项目有做些活动，且价位非常优惠，接待点地址：福州市晋安区桂湖。也希望您继续关注'))