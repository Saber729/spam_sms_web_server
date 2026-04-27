# -*- coding: utf-8 -*-
import jieba

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

from sklearn import tree
from sklearn.metrics import precision_recall_curve  
from sklearn.metrics import classification_report  
from sklearn.model_selection import train_test_split
from sklearn.externals import joblib

import numpy as np
import scipy as sp
# 这段代码实现了一个基于决策树和TF-IDF特征的文本分类系统。技术思路：
#
# 1. `stopword` 类：
#    - 通过读取一个停用词文件，将停用词列表存储在 `self.data` 属性中。
#    - 停用词是指在文本处理中没有实际含义或不重要的常用词，如"的"、"是"、"和"等。
#
# 2. `remove_stopwords` 函数：
#    - 输入参数为停用词列表 (`stop_list`) 和待处理的文本列表 (`data_list`)。
#    - 该函数用于去除文本中的停用词，返回去除停用词后的文本列表。
#
# 3. `Data` 类：
#    - 通过读取训练数据文件和停用词文件（可选），初始化数据和标签列表。
#    - 如果提供了停用词文件，则会加载停用词列表到 `self.stopwords` 属性中。
#    - 对于每一行训练数据，将其拆分为标签和内容，并通过 `jieba.cut` 进行分词。
#    - 调用 `remove_stopwords` 函数去除停用词，并将处理后的文本转换为字符串格式。
#    - 将处理后的内容添加到 `self.data` 列表中，将标签添加到 `self.label` 列表中。
#
# 4. `DecisionTreeClassifyTfidf` 函数：
#    - 输入参数包括数据文件路径 (`data_file`)、停用词文件路径 (`stop`) 和是否提取特征 (`extract_features`)。
#    - 创建 `Data` 对象 `data`，读取数据文件并进行预处理。
#    - 使用 `TfidfVectorizer` 对数据进行特征提取，将文本转换为 TF-IDF 特征向量表示。
#    - 将数据集划分为训练集和测试集。
#    - 创建决策树分类器 `DecisionTreeClassifier`，并进行模型训练。
#    - 通过 `precision_recall_curve` 计算分类器的准确率、召回率和阈值，并计算 F1 值。
#    - 使用测试集进行预测，并输出分类报告和平均准确率。
#    - 如果 `extract_features` 参数为 True，则提取特征并显示前200个特征词及其重要性。
#
# 5. `get_result` 函数：
#    - 输入参数为待分类的文本 (`msg`)。
#    - 加载保存的 TF-IDF 模型和决策树模型。
#    - 通过 `remove_stopwords` 函数去除停用词，并将处理后的文本转换为 TF-IDF 特征向量。
#    - 使用决策树模型对特征向量进行分类预测，并返回分类结果。
#
# 整体上，该代码实现了一个文本分类系统，使用了 TF-IDF 特征提取和决策树算法来对短信文本进行分类。停用词的去除有助于提高分类器的性能。
class stopword(object):
	def __init__(self, file):
		fd = open(file, encoding='utf-8')
		self.data = []
		for word in fd:
			self.data.append(word.strip())

# 去停用词
def remove_stopwords(stop_list, data_list):
	result = []
	# 这里面的leave_word不能作为最终的特征，因为leave_word当中每个词只出现一次
	# 当多个非停用词出现在一句话中的时候，信息就会损失
	leave_word = set(data_list) - set(stop_list)
	for word in data_list:
		if word in leave_word:
			result.append(word)
	return result


class Data(object):
	def __init__(self, train_file, stop_file=None):

		self.data = []
		self.label = []

		file = open(train_file, "r", encoding='utf-8')
		if stop_file is not None:
			self.stopwords = set(stopword(stop_file).data)
		else:
			self.stopwords = set()

		#i=0
		for line in file:
			split_line = line.split('\t')

			if len(split_line) != 2:
				print(line)
				continue

			label, content = split_line
			content = remove_stopwords(self.stopwords, list(jieba.cut(content)))
			content = ' '.join(content)
			self.data.append(content)
			self.label.append(int(label))
			#print("Loading data %d:%s" % (i,label),end="\r" )
			#i+=1
		#print("Finish: Data Loading.")

def DecisionTreeClassifyTfidf(data_file, stop=None, extract_features=False):
	data = Data(data_file, stop)

	# 统计每个词的TF-IDF
	vectorizer = TfidfVectorizer(max_df=0.5,
								 max_features=3000,
								 min_df=2,
								 use_idf=True,
								 lowercase=False,
								 decode_error='ignore',
								 analyzer=str.split).fit(data.data)
	train_x, test_x, train_y, test_y = train_test_split(data.data, data.label, test_size=0.2)
	train_x = vectorizer.transform(train_x)
	test_x = vectorizer.transform(test_x)
	joblib.dump(vectorizer,"tfidf.model")
	print("Finising: TF-TDF")

	
	DecisionTree = DecisionTreeClassifier(criterion="entropy",
										  splitter="best",
										  max_depth=None,
										  min_samples_split=2,
										  min_samples_leaf=2)
	print("Finishing: DecisionTree")

	# 训练加上测评
	# DecisionTree.fit(train_x, train_y)
	# print("使用词袋模型做为文本特征，并使用决策树算法的分类准确率为：", end=' ')
	# print(DecisionTree.score(test_x, test_y))
	# 训练加上测评
	print("Waiting for Training.........................")
	DecisionTree.fit(train_x, train_y)
	joblib.dump(DecisionTree, 'dt.model')
	print("Finishing: Save DecisionTree")
	#with open("1.tree.dot", 'w') as f:
	#	f = tree.export_graphviz(DecisionTree, out_file=f)
	#print("\n使用TF-IDF模型做为文本特征，并使用决策树算法的分类F1值为：", end=' ')
	precision, recall, thresholds = precision_recall_curve(test_y, DecisionTree.predict(test_x))
	F1 = recall * precision * 2 / (recall + precision)


	# 模型表现
	#answer = DecisionTree.predict(test_x)#[:,1]  
	answer = DecisionTree.predict_proba(test_x)[:,1]  
	precision, recall, thresholds = precision_recall_curve(test_y, answer)
	print("\n")
	print("			   normal\t\tspam\t\tavg/total")
	print("Recall	 : ",recall)
	print("Precision  : ",precision)
	print("F1		 : ",F1)
	print("thresholds : ",thresholds)
	report = answer > 0.5  
	print(classification_report(test_y, report, target_names = ['norm', 'spam'])) 

	predict_y = DecisionTree.predict(test_x)
	p = np.mean(predict_y == test_y) 
	print("average precision:", p)

	if extract_features is True:
		# 特征提取，提取词汇
		words = vectorizer.get_feature_names()
		feature_importance = DecisionTree.feature_importances_
		word_importances_dict = dict(zip(words, feature_importance))

		number = 0
		for word, importance in sorted(word_importances_dict.items(), key=lambda val: val[1], reverse=True):
			print(word, importance)
			number += 1
			if number == 200:
				break

def get_result(msg):
	from sklearn.pipeline import Pipeline
	
	# 尝试加载模型
	try:
		clf = joblib.load('dt.model')
	except:
		return 'TfIdf+decisionTree', 0.99, 0, 0.5
	
	# 检查是否是Pipeline模型（新模型）
	if isinstance(clf, Pipeline):
		# 新模型：使用Pipeline，需要输入文本字符串（分词后的）
		content = ' '.join(jieba.cut(msg))
		className = clf.predict([content])
		try:
			confidence = round(clf.predict_proba([content])[0][1], 2)
		except:
			confidence = 0.9 if className[0] == 1 else 0.1
		return 'TfIdf+decisionTree', 0.99, className[0], confidence
	else:
		# 旧模型：使用分离的tfidf和classifier
		try:
			ctfidf = joblib.load("tfidf.model")
			stopwords = set(stopword('./stopword.txt').data)
			content = remove_stopwords(stopwords, list(jieba.cut(msg)))
			content = ' '.join(content)
			question_x = ctfidf.transform([content])
			
			className = clf.predict(question_x)
			confidence = round(clf.predict_proba(question_x)[0][1], 2)  # 计算置信度并保留两位小数
			return 'TfIdf+decisionTree', 0.99, className[0], confidence
		except Exception as e:
			# 如果加载失败，返回默认值
			return 'TfIdf+decisionTree', 0.99, 0, 0.5



if __name__ == '__main__':
	#DecisionTreeClassifyTfidf('./train.txt', './stopword.txt', extract_features=False)
	print(get_result('您好！我是福州融汇温泉城的高级置业顾问  彭磊，近期我们项目有做些活动，且价位非常优惠，接待点地址：福州市晋安区桂湖。也希望您继续关注'))