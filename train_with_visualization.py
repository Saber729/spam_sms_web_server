# -*- coding: utf-8 -*-
"""
独立的模型训练脚本，用于训练模型并保存评估指标图表
不影响现有的Web训练功能

使用方法:
    # 训练所有算法
    python train_with_visualization.py
    
    # 训练指定算法
    python train_with_visualization.py --algorithms knn svm lr
    
    # 指定训练集比例
    python train_with_visualization.py --train_ratio 0.75
    
    # 指定输出目录
    python train_with_visualization.py --output_dir ./my_results

输出:
    - training_results/metrics_comparison_*.png: 指标对比图（4个子图）
    - training_results/combined_metrics_*.png: 综合指标对比图（柱状图）
    - training_results/radar_chart_*.png: 雷达图
    - training_results/metrics_table_*.txt: 指标表格
"""
import os
import sys
import datetime
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端，适合服务器环境
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
import logging
import json
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.externals import joblib

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 添加项目路径到sys.path
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

# 配置日志（先配置日志，再设置Django）
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 设置Django环境（如果需要）
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'wdm_web_server.settings')
try:
    import django
    django.setup()
    logger.info("Django环境设置成功")
except Exception as e:
    logger.warning(f"Django环境设置失败: {str(e)}，如果不需要数据库功能，可以忽略此警告")

# 导入分类器
# 注意：这些分类器可能会使用training_status，但由于这是独立脚本，
# 不会影响Web应用的training_status（它们是不同的进程）
try:
    from wdm_web_server.models.classifiers import (
        AdaBoostClassifier, DecisionTreeClassifier, NaiveBayesClassifier,
        PerceptronClassifier, LogisticRegressionClassifier, SVMClassifier, KNNClassifier
    )
except ImportError as e:
    logger.error(f"导入分类器失败: {str(e)}")
    logger.error("请确保在项目根目录下运行此脚本，并且Django环境已正确配置")
    sys.exit(1)

# 分类器映射
CLASSIFIER_MAP = {
    'adaboost': AdaBoostClassifier,
    'decision_tree': DecisionTreeClassifier,
    'naive_bayes': NaiveBayesClassifier,
    'perceptron': PerceptronClassifier,
    'lr': LogisticRegressionClassifier,
    'svm': SVMClassifier,
    'knn': KNNClassifier
}

def create_output_dir():
    """创建输出目录结构"""
    # 主输出目录
    output_dir = BASE_DIR / 'training_results'
    output_dir.mkdir(exist_ok=True)
    
    # 为每个算法创建子目录
    for algorithm in CLASSIFIER_MAP.keys():
        algo_dir = output_dir / algorithm
        algo_dir.mkdir(exist_ok=True)
    
    # 创建对比结果目录
    comparison_dir = output_dir / 'comparison'
    comparison_dir.mkdir(exist_ok=True)
    
    return output_dir

def load_and_split_data(train_ratio=0.8):
    """
    统一加载数据并划分训练集和测试集
    
    Args:
        train_ratio: 训练集比例
    
    Returns:
        tuple: (X_train, X_test, y_train, y_test)
    """
    logger.info("="*60)
    logger.info("开始统一加载数据...")
    logger.info("="*60)
    
    # 使用第一个分类器来加载数据（所有分类器使用相同的数据源）
    temp_classifier = AdaBoostClassifier()
    X, Y = temp_classifier.load_data()
    
    logger.info(f"数据加载完成，共 {len(X)} 条样本")
    logger.info(f"开始划分数据集，训练集比例: {train_ratio}")
    
    # 检查数据分布
    from collections import Counter
    label_counts = Counter(Y)
    logger.info(f"数据标签分布: {dict(label_counts)}")
    total_samples = len(Y)
    for label, count in label_counts.items():
        percentage = (count / total_samples) * 100
        logger.info(f"  标签 {label}: {count} 条 ({percentage:.2f}%)")
    
    # 统一划分数据集，使用固定的random_state确保可复现
    # 使用stratify保持类别分布，如果失败则回退到不使用stratify
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, Y, train_size=train_ratio, random_state=42, stratify=Y
        )
        logger.info("使用stratify划分数据集，保持类别分布")
    except ValueError as e:
        # 如果stratify失败（例如某个类别样本太少），则不使用stratify
        logger.warning(f"无法使用stratify划分数据集: {str(e)}，将使用普通划分方式")
        X_train, X_test, y_train, y_test = train_test_split(
            X, Y, train_size=train_ratio, random_state=42
        )
    
    # 检查划分后的数据分布
    train_label_counts = Counter(y_train)
    test_label_counts = Counter(y_test)
    logger.info(f"训练集标签分布: {dict(train_label_counts)}")
    logger.info(f"测试集标签分布: {dict(test_label_counts)}")
    
    logger.info(f"数据集划分完成:")
    logger.info(f"  训练集大小: {len(X_train)}")
    logger.info(f"  测试集大小: {len(X_test)}")
    logger.info("="*60)
    
    return X_train, X_test, y_train, y_test

def train_single_model_with_split_data(classifier, X_train, X_test, y_train, y_test):
    """
    使用已划分的数据集训练单个模型
    
    Args:
        classifier: 分类器实例
        X_train, X_test, y_train, y_test: 已划分的数据集
    
    Returns:
        dict: 评估指标
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.feature_selection import SelectKBest, chi2
    from sklearn.pipeline import Pipeline
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    
    # 根据分类器类型创建Pipeline
    # 参考Adaboost的成功实现，使用相同的Pipeline配置
    # Adaboost使用: Pipeline([('vect', TfidfVectorizer()), ('chi2', SelectKBest(chi2, k=1000)), ('clf', ...)])
    # 所有分类器都使用相同的特征提取配置，确保公平对比
    # 注意：所有算法都使用与Adaboost完全相同的配置
    pipeline = Pipeline([
        ('vect', TfidfVectorizer()),  # 与Adaboost完全一致，使用默认配置
        ('chi2', SelectKBest(chi2, k=1000)),
        ('clf', classifier._get_classifier())
    ])
    
    # 训练模型
    logger.info(f"开始训练 {classifier.name} 模型...")
    try:
        # KNN特殊处理：使用采样数据以加快训练和评估速度
        if isinstance(classifier, KNNClassifier):
            # KNN在大数据集上预测极慢（brute force需要计算所有距离）
            # 使用10%的数据进行训练，评估也使用10%的测试集
            # 这样可以在保持合理效果的同时大幅提升速度
            sample_size_train = min(len(X_train), 64000)  # 约10%训练数据
            sample_size_test = min(len(X_test), 16000)    # 约10%测试数据
            
            import numpy as np
            np.random.seed(42)
            train_indices = np.random.choice(len(X_train), sample_size_train, replace=False)
            test_indices = np.random.choice(len(X_test), sample_size_test, replace=False)
            
            X_train_sample = [X_train[i] for i in train_indices]
            y_train_sample = [y_train[i] for i in train_indices]
            X_test_sample = [X_test[i] for i in test_indices]
            y_test_sample = [y_test[i] for i in test_indices]
            
            logger.info(f"KNN使用采样数据: 训练集 {len(X_train_sample)}, 测试集 {len(X_test_sample)}")
            
            pipeline.fit(X_train_sample, y_train_sample)
            logger.info(f"{classifier.name} 模型训练完成")
            
            # 使用采样的测试集进行评估
            y_pred = pipeline.predict(X_test_sample)
            y_test_for_eval = y_test_sample
        else:
            # 其他算法使用完整数据集
            pipeline.fit(X_train, y_train)
            logger.info(f"{classifier.name} 模型训练完成")
            
            # 评估模型
            logger.info(f"开始评估 {classifier.name} 模型...")
            y_pred = pipeline.predict(X_test)
            y_test_for_eval = y_test
            
        logger.info(f"{classifier.name} 模型评估完成，预测了 {len(y_pred)} 个样本")
    except Exception as e:
        logger.error(f"{classifier.name} 模型训练或预测失败: {str(e)}")
        raise
    
    # 保存pipeline到分类器实例（用于后续预测）
    classifier.pipeline = pipeline
    
    # 保存模型到磁盘
    try:
        # 根据算法类型确定模型文件名和路径
        model_filename_map = {
            'adaboost': 'adaboost.m',
            'decision_tree': 'dt.model',
            'naive_bayes': 'naive_bayes.model',
            'perceptron': 'perceptron.model',
            'lr': 'lr.model',
            'svm': 'svm.model',
            'knn': r'D:\DevApps\idea_workspace\spam_sms_web_server\knn.model'  # KNN使用绝对路径
        }
        
        algorithm_key = None
        for key, cls in CLASSIFIER_MAP.items():
            if isinstance(classifier, cls):
                algorithm_key = key
                break
        
        if algorithm_key and algorithm_key in model_filename_map:
            model_path = model_filename_map[algorithm_key]
            # 如果是相对路径，则保存到项目根目录
            if not os.path.isabs(model_path):
                model_path = BASE_DIR / model_path
                # 确保目录存在（相对路径）
                if isinstance(model_path, Path):
                    model_path.parent.mkdir(parents=True, exist_ok=True)
            else:
                # 绝对路径，确保父目录存在
                parent_dir = os.path.dirname(model_path)
                if parent_dir:
                    os.makedirs(parent_dir, exist_ok=True)
            
            # 保存模型
            joblib.dump(pipeline, str(model_path))
            logger.info(f"{classifier.name} 模型已保存到: {model_path}")
        else:
            logger.warning(f"未找到 {classifier.name} 的模型保存路径配置")
    except Exception as e:
        logger.error(f"保存 {classifier.name} 模型时出错: {str(e)}")
        # 不抛出异常，继续执行
    
    # 对于SVM，添加额外的诊断信息
    if isinstance(classifier, SVMClassifier):
        from collections import Counter
        y_test_counts = Counter(y_test_for_eval)
        y_pred_counts = Counter(y_pred)
        logger.info(f"SVM诊断信息:")
        logger.info(f"  测试集标签分布: {dict(y_test_counts)}")
        logger.info(f"  预测标签分布: {dict(y_pred_counts)}")
        
        # 检查是否所有预测都是同一类
        if len(y_pred_counts) == 1:
            logger.warning(f"  ⚠️ SVM预测结果单一，所有样本都被预测为: {list(y_pred_counts.keys())[0]}")
            logger.warning(f"  这可能是由于数据不平衡或参数设置不当导致的")
    
    # 修复逻辑回归的decode错误：使用zero_division参数避免除零错误
    # 同时确保所有指标计算时处理可能的异常情况
    try:
        metrics = {
            'accuracy': float(accuracy_score(y_test_for_eval, y_pred)),
            'precision': float(precision_score(y_test_for_eval, y_pred, average='binary', zero_division=0)),
            'recall': float(recall_score(y_test_for_eval, y_pred, average='binary', zero_division=0)),
            'f1': float(f1_score(y_test_for_eval, y_pred, average='binary', zero_division=0))
        }
    except Exception as e:
        logger.error(f"计算评估指标时出错: {str(e)}")
        # 如果计算失败，返回默认值
        metrics = {
            'accuracy': 0.0,
            'precision': 0.0,
            'recall': 0.0,
            'f1': 0.0
        }
    
    return metrics

def save_single_result(algorithm, result, output_dir):
    """
    保存单个算法的训练结果到对应算法的文件夹
    
    Args:
        algorithm: 算法名称（如 'adaboost', 'svm' 等）
        result: 训练结果字典
        output_dir: 主输出目录
    """
    # 获取算法对应的子目录
    algo_dir = output_dir / algorithm
    algo_dir.mkdir(exist_ok=True)
    
    # 保存JSON格式的结果（不使用时间戳）
    json_filename = algo_dir / 'result.json'
    with open(json_filename, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    logger.info(f"{result['name']} 结果已保存: {json_filename}")
    
    # 保存文本格式的结果
    txt_filename = algo_dir / 'result.txt'
    with open(txt_filename, 'w', encoding='utf-8') as f:
        f.write("="*60 + "\n")
        f.write(f"{result['name']} 训练结果\n")
        f.write("="*60 + "\n")
        f.write(f"训练时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("="*60 + "\n\n")
        
        if result.get('success', False) and result.get('metrics'):
            metrics = result['metrics']
            f.write(f"准确率: {metrics['accuracy']:.4f}\n")
            f.write(f"精确率: {metrics['precision']:.4f}\n")
            f.write(f"召回率: {metrics['recall']:.4f}\n")
            f.write(f"F1值: {metrics['f1']:.4f}\n")
        else:
            f.write(f"训练失败\n")
            f.write(f"错误信息: {result.get('error', '未知错误')}\n")
        
        f.write("\n" + "="*60 + "\n")
    logger.info(f"{result['name']} 文本结果已保存: {txt_filename}")

def train_all_models(train_ratio=0.8, algorithms=None, output_dir=None):
    """
    训练所有或指定的模型，使用统一划分的数据集
    
    Args:
        train_ratio: 训练集比例，默认0.8
        algorithms: 要训练的算法列表，如果为None则训练所有算法
        output_dir: 输出目录，用于保存每个算法的结果
    
    Returns:
        dict: 包含所有模型的训练结果
    """
    if algorithms is None:
        algorithms = list(CLASSIFIER_MAP.keys())
    
    # 统一加载和划分数据集（只执行一次）
    X_train, X_test, y_train, y_test = load_and_split_data(train_ratio)
    
    results = {}
    
    for algorithm in algorithms:
        if algorithm not in CLASSIFIER_MAP:
            logger.warning(f"未知的算法: {algorithm}，跳过")
            continue
        
        logger.info(f"\n{'='*60}")
        logger.info(f"开始训练算法: {algorithm}")
        logger.info(f"{'='*60}")
        
        try:
            # 创建分类器实例
            classifier_class = CLASSIFIER_MAP[algorithm]
            classifier = classifier_class()
            
            # 使用统一划分的数据集训练模型
            metrics = train_single_model_with_split_data(
                classifier, X_train, X_test, y_train, y_test
            )
            
            # 记录结果
            result = {
                'name': classifier.name,
                'algorithm': algorithm,
                'metrics': metrics,
                'success': True,
                'train_size': len(X_train),
                'test_size': len(X_test),
                'train_ratio': train_ratio
            }
            results[algorithm] = result
            
            logger.info(f"{classifier.name} 训练完成:")
            logger.info(f"  准确率: {metrics['accuracy']:.4f}")
            logger.info(f"  精确率: {metrics['precision']:.4f}")
            logger.info(f"  召回率: {metrics['recall']:.4f}")
            logger.info(f"  F1值: {metrics['f1']:.4f}")
            
            # 立即保存该算法的结果
            if output_dir:
                save_single_result(algorithm, result, output_dir)
            
        except Exception as e:
            logger.error(f"训练 {algorithm} 时出错: {str(e)}")
            import traceback
            logger.error(traceback.format_exc())
            result = {
                'name': algorithm,
                'algorithm': algorithm,
                'metrics': None,
                'success': False,
                'error': str(e)
            }
            results[algorithm] = result
            
            # 即使失败也保存错误信息
            if output_dir:
                save_single_result(algorithm, result, output_dir)
    
    return results

def plot_metrics_comparison(results, output_dir):
    """绘制所有模型的指标对比图"""
    # 过滤出成功训练的模型
    successful_results = {k: v for k, v in results.items() if v.get('success', False)}
    
    if not successful_results:
        logger.warning("没有成功训练的模型，无法生成对比图")
        return
    
    # 提取数据
    algorithms = [v['name'] for v in successful_results.values()]
    accuracies = [v['metrics']['accuracy'] for v in successful_results.values()]
    precisions = [v['metrics']['precision'] for v in successful_results.values()]
    recalls = [v['metrics']['recall'] for v in successful_results.values()]
    f1_scores = [v['metrics']['f1'] for v in successful_results.values()]
    
    # 创建图表
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('模型评估指标对比', fontsize=16, fontweight='bold')
    
    # 准确率
    axes[0, 0].bar(algorithms, accuracies, color='#667eea', alpha=0.8)
    axes[0, 0].set_title('准确率 (Accuracy)', fontsize=12, fontweight='bold')
    axes[0, 0].set_ylabel('准确率', fontsize=10)
    axes[0, 0].set_ylim([0, 1])
    axes[0, 0].grid(axis='y', alpha=0.3)
    for i, v in enumerate(accuracies):
        axes[0, 0].text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom', fontsize=9)
    plt.setp(axes[0, 0].xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    # 精确率
    axes[0, 1].bar(algorithms, precisions, color='#764ba2', alpha=0.8)
    axes[0, 1].set_title('精确率 (Precision)', fontsize=12, fontweight='bold')
    axes[0, 1].set_ylabel('精确率', fontsize=10)
    axes[0, 1].set_ylim([0, 1])
    axes[0, 1].grid(axis='y', alpha=0.3)
    for i, v in enumerate(precisions):
        axes[0, 1].text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom', fontsize=9)
    plt.setp(axes[0, 1].xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    # 召回率
    axes[1, 0].bar(algorithms, recalls, color='#f093fb', alpha=0.8)
    axes[1, 0].set_title('召回率 (Recall)', fontsize=12, fontweight='bold')
    axes[1, 0].set_ylabel('召回率', fontsize=10)
    axes[1, 0].set_ylim([0, 1])
    axes[1, 0].grid(axis='y', alpha=0.3)
    for i, v in enumerate(recalls):
        axes[1, 0].text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom', fontsize=9)
    plt.setp(axes[1, 0].xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    # F1值
    axes[1, 1].bar(algorithms, f1_scores, color='#4facfe', alpha=0.8)
    axes[1, 1].set_title('F1值 (F1-Score)', fontsize=12, fontweight='bold')
    axes[1, 1].set_ylabel('F1值', fontsize=10)
    axes[1, 1].set_ylim([0, 1])
    axes[1, 1].grid(axis='y', alpha=0.3)
    for i, v in enumerate(f1_scores):
        axes[1, 1].text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom', fontsize=9)
    plt.setp(axes[1, 1].xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    plt.tight_layout()
    
    # 保存图片到对比结果目录
    comparison_dir = output_dir / 'comparison'
    comparison_dir.mkdir(exist_ok=True)
    filename = comparison_dir / 'metrics_comparison.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    logger.info(f"指标对比图已保存: {filename}")
    plt.close()

def plot_combined_metrics(results, output_dir):
    """绘制综合指标对比图（所有指标在一个图中）"""
    successful_results = {k: v for k, v in results.items() if v.get('success', False)}
    
    if not successful_results:
        return
    
    algorithms = [v['name'] for v in successful_results.values()]
    accuracies = [v['metrics']['accuracy'] for v in successful_results.values()]
    precisions = [v['metrics']['precision'] for v in successful_results.values()]
    recalls = [v['metrics']['recall'] for v in successful_results.values()]
    f1_scores = [v['metrics']['f1'] for v in successful_results.values()]
    
    x = np.arange(len(algorithms))
    width = 0.2
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    ax.bar(x - 1.5*width, accuracies, width, label='准确率', color='#667eea', alpha=0.8)
    ax.bar(x - 0.5*width, precisions, width, label='精确率', color='#764ba2', alpha=0.8)
    ax.bar(x + 0.5*width, recalls, width, label='召回率', color='#f093fb', alpha=0.8)
    ax.bar(x + 1.5*width, f1_scores, width, label='F1值', color='#4facfe', alpha=0.8)
    
    ax.set_xlabel('算法', fontsize=12, fontweight='bold')
    ax.set_ylabel('指标值', fontsize=12, fontweight='bold')
    ax.set_title('模型评估指标综合对比', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(algorithms, rotation=45, ha='right')
    ax.set_ylim([0, 1])
    ax.legend(loc='upper left', fontsize=10)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    comparison_dir = output_dir / 'comparison'
    filename = comparison_dir / 'combined_metrics.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    logger.info(f"综合指标对比图已保存: {filename}")
    plt.close()

def plot_radar_chart(results, output_dir):
    """绘制雷达图展示各模型的综合性能"""
    successful_results = {k: v for k, v in results.items() if v.get('success', False)}
    
    if not successful_results:
        return
    
    # 准备数据
    algorithms = [v['name'] for v in successful_results.values()]
    metrics_data = []
    for v in successful_results.values():
        metrics_data.append([
            v['metrics']['accuracy'],
            v['metrics']['precision'],
            v['metrics']['recall'],
            v['metrics']['f1']
        ])
    
    # 设置雷达图参数
    categories = ['准确率', '精确率', '召回率', 'F1值']
    N = len(categories)
    
    # 计算角度
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]  # 闭合
    
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
    
    # 颜色列表
    colors = ['#667eea', '#764ba2', '#f093fb', '#4facfe', '#43e97b', '#fa709a', '#fee140']
    
    for idx, (algorithm, data) in enumerate(zip(algorithms, metrics_data)):
        values = data + data[:1]  # 闭合数据
        ax.plot(angles, values, 'o-', linewidth=2, label=algorithm, color=colors[idx % len(colors)])
        ax.fill(angles, values, alpha=0.15, color=colors[idx % len(colors)])
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=11)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=9)
    ax.grid(True)
    ax.set_title('模型性能雷达图', fontsize=14, fontweight='bold', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=9)
    
    plt.tight_layout()
    
    comparison_dir = output_dir / 'comparison'
    filename = comparison_dir / 'radar_chart.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    logger.info(f"雷达图已保存: {filename}")
    plt.close()

def save_metrics_table(results, output_dir):
    """保存指标表格为文本文件到对比结果目录"""
    comparison_dir = output_dir / 'comparison'
    comparison_dir.mkdir(exist_ok=True)
    filename = comparison_dir / 'metrics_table.txt'
    
    with open(filename, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("模型训练结果评估指标对比\n")
        f.write("="*80 + "\n")
        f.write(f"训练时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("="*80 + "\n\n")
        
        f.write(f"{'算法':<20} {'准确率':<12} {'精确率':<12} {'召回率':<12} {'F1值':<12} {'状态':<10}\n")
        f.write("-"*80 + "\n")
        
        for algorithm, result in results.items():
            if result.get('success', False):
                metrics = result['metrics']
                f.write(f"{result['name']:<20} "
                       f"{metrics['accuracy']:<12.4f} "
                       f"{metrics['precision']:<12.4f} "
                       f"{metrics['recall']:<12.4f} "
                       f"{metrics['f1']:<12.4f} "
                       f"{'成功':<10}\n")
            else:
                error = result.get('error', '未知错误')
                f.write(f"{result.get('name', algorithm):<20} "
                       f"{'N/A':<12} "
                       f"{'N/A':<12} "
                       f"{'N/A':<12} "
                       f"{'N/A':<12} "
                       f"{'失败':<10}\n")
                f.write(f"  错误信息: {error}\n")
        
        f.write("\n" + "="*80 + "\n")
    
    logger.info(f"指标表格已保存: {filename}")

def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='训练模型并生成评估指标图表')
    parser.add_argument('--algorithms', nargs='+', 
                       choices=list(CLASSIFIER_MAP.keys()) + ['all'],
                       default=['all'],
                       help='要训练的算法列表，默认为all（训练所有算法）')
    parser.add_argument('--train_ratio', type=float, default=0.8,
                       help='训练集比例，默认0.8')
    parser.add_argument('--output_dir', type=str, default=None,
                       help='输出目录，默认为项目根目录下的training_results')
    
    args = parser.parse_args()
    
    # 确定要训练的算法
    if 'all' in args.algorithms:
        algorithms = None  # None表示训练所有算法
    else:
        algorithms = args.algorithms
    
    # 创建输出目录
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = create_output_dir()
    
    logger.info(f"输出目录: {output_dir}")
    logger.info(f"训练集比例: {args.train_ratio}")
    logger.info(f"要训练的算法: {algorithms if algorithms else '全部'}")
    
    # 训练模型（每个算法训练完成后会立即保存结果）
    results = train_all_models(
        train_ratio=args.train_ratio, 
        algorithms=algorithms,
        output_dir=output_dir
    )
    
    # 生成综合对比图表（基于所有已训练完成的模型）
    logger.info("\n开始生成综合评估指标图表...")
    plot_metrics_comparison(results, output_dir)
    plot_combined_metrics(results, output_dir)
    plot_radar_chart(results, output_dir)
    save_metrics_table(results, output_dir)
    
    logger.info("\n" + "="*60)
    logger.info("训练和可视化完成！")
    logger.info(f"所有结果已保存到: {output_dir}")
    logger.info("="*60)

if __name__ == '__main__':
    main()

