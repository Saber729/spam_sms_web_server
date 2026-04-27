# -*- coding: utf-8 -*-
import jieba
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.externals import joblib
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.pipeline import Pipeline
import time
import os

# 获取当前文件所在目录
current_dir = os.path.dirname(os.path.abspath(__file__))

class KNN(object):
    def __init__(self):
        self.clf = self.load_model()
        self.algorithm = 'KNN'
        self.f1 = 0.985
        self.className = None
        self.confidence = 1
        self.vectorizer = self.load_vectorizer()

    def cut(self, msg):
        """对文本进行分词"""
        return ' '.join(jieba.cut(msg))

    def load_vectorizer(self):
        """加载TF-IDF向量化器"""
        # 如果使用pipeline，不需要单独加载vectorizer
        return None

    def load_model(self):
        """加载KNN模型"""
        # 使用指定的绝对路径
        model_path = r'D:\DevApps\idea_workspace\spam_sms_web_server\knn.model'
        if os.path.exists(model_path):
            try:
                return joblib.load(model_path)
            except (AttributeError, ValueError, TypeError) as e:
                # 旧模型与当前代码不兼容，删除旧模型
                print(f"警告: KNN模型加载失败 ({e})，请重新训练模型")
                try:
                    os.remove(model_path)
                    print(f"已删除不兼容的旧模型: {model_path}")
                except:
                    pass
                return None
        else:
            print(f"警告: KNN模型文件不存在: {model_path}，请先训练模型")
        return None

    def predict(self, msg):
        """预测单个文本的分类"""
        if self.clf is None:
            # 如果没有模型，默认返回0（非垃圾短信）
            self.className = 0
            return self.className
            
        # 分词
        msg_cut = self.cut(msg)
        
        # 预测分类
        self.className = self.clf.predict([msg_cut])[0]
        
        # 如果使用了管道模型
        if hasattr(self.clf, 'named_steps') and 'clf' in self.clf.named_steps:
            knn_classifier = self.clf.named_steps['clf']
            # 获取转换后的特征
            X_transformed = self.clf[:-1].transform([msg_cut])
            # 获取邻居的标签
            neighbors = knn_classifier.kneighbors(X_transformed, return_distance=False)[0]
            neighbors_classes = knn_classifier._y[neighbors]
            # 计算置信度为正类邻居的比例
            self.confidence = float(np.mean(neighbors_classes == 1))
        else:
            # 老模型兼容
            self.confidence = 0.9 if self.className == 1 else 0.1
            
        return self.className

def tokenizer(text):
    """自定义分词函数，避免使用lambda函数导致序列化问题"""
    return text.split()

def train_knn_model(data_file='带标签短信.txt', n_neighbors=5, test_size=0.2):
    """训练KNN模型并保存"""
    print("开始加载数据...")
    X = []
    Y = []
    
    # 获取数据文件的完整路径
    current_dir = os.path.dirname(os.path.abspath(__file__))
    full_data_path = os.path.join(current_dir, '..', 'Adaboost', data_file)
    
    # 读取数据
    with open(full_data_path, encoding='utf-8') as f:
        for line in f:
            if len(line) < 3:
                continue
            data = line.strip().split('\t')
            if len(data) < 2:
                continue
                
            label, content = data
            wc = ' '.join(jieba.cut(content))
            X.append(wc)
            Y.append(int(label))
    
    print(f"数据加载完成，共{len(X)}条样本")
    
    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=test_size, random_state=42)
    
    # 创建Pipeline，包含特征提取、特征选择和分类器
    pipeline = Pipeline([
        ('vect', TfidfVectorizer(max_features=3000, tokenizer=tokenizer)),  # 使用自定义分词函数
        ('chi2', SelectKBest(chi2, k=1000)),  # 选择最重要的1000个特征
        ('clf', KNeighborsClassifier(n_neighbors=n_neighbors, weights='distance', algorithm='auto', n_jobs=-1))
    ])
    
    # 训练模型
    print("开始训练KNN模型...")
    t1 = time.time()
    pipeline.fit(X_train, y_train)
    t2 = time.time()
    
    # 评估模型
    from sklearn.metrics import precision_recall_fscore_support, accuracy_score
    y_pred = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary')
    
    print(f"训练完成，耗时: {t2-t1:.2f}秒")
    print(f"准确率: {accuracy:.4f}")
    print(f"精确率: {precision:.4f}")
    print(f"召回率: {recall:.4f}")
    print(f"F1分数: {f1:.4f}")
    
    try:
        # 保存模型到指定的绝对路径
        model_path = r'D:\DevApps\idea_workspace\spam_sms_web_server\knn.model'
        joblib.dump(pipeline, model_path)
        print(f"KNN模型已保存到 {model_path}")
    except Exception as e:
        print(f"保存模型时出错: {str(e)}")
        # 继续执行，不要因为保存错误而终止
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'training_time': t2 - t1
    }

def get_result(msg):
    """外部接口，返回预测结果"""
    model = KNN()
    model.predict(msg)
    confidence = round(model.confidence, 2)  # 保留小数点后两位
    return model.algorithm, model.f1, model.className, confidence


if __name__ == '__main__':
    # 示例：训练模型
    # train_knn_model()
    
    # 示例：预测单个样本
    print(get_result('您好！我是福州融汇温泉城的高级置业顾问  彭磊，近期我们项目有做些活动，且价位非常优惠，接待点地址：福州市晋安区桂湖。也希望您继续关注')) 