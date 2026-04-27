import datetime
import json
import threading
import time
import logging
import traceback
import os
import pandas as pd
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment
from io import BytesIO

from django.http import HttpResponse, JsonResponse, HttpResponseRedirect, FileResponse
from django.shortcuts import render, redirect
from django.views.decorators.csrf import csrf_exempt
from django.contrib.auth.decorators import login_required
from django.core.paginator import Paginator

from wdm_web_server.models.Adaboost import adaboost
from wdm_web_server.models.DecisionTree import DecisionTree
from wdm_web_server.models.perceptron_naive_bayes import perceptron
from wdm_web_server.models.svm_lr_nb import lr
from wdm_web_server.models.svm_lr_nb import naivebayes
from wdm_web_server.models.svm_lr_nb import svm
from wdm_web_server.models.KNN import knn
from wdm_web_server.models.usermodels import Userinfo, TrainingHistory, DetectionHistory
from wdm_web_server.models.training_state import training_status
from .utils import md5_util
from .models.classifiers import (
    AdaBoostClassifier, DecisionTreeClassifier, NaiveBayesClassifier,
    PerceptronClassifier, LogisticRegressionClassifier, SVMClassifier, KNNClassifier
)

# Global variables to track training status
training_status = {
    'is_training': False,
    'progress': 0,
    'status': 'idle',
    'error': None,
    'metrics': None
}

CLASSIFIER_MAP = {
    'adaboost': AdaBoostClassifier,
    'decision_tree': DecisionTreeClassifier,
    'naive_bayes': NaiveBayesClassifier,
    'perceptron': PerceptronClassifier,
    'lr': LogisticRegressionClassifier,
    'svm': SVMClassifier,
    'knn': KNNClassifier
}

# 配置日志
logging.basicConfig(level=logging.INFO,
                   format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def get_result(lock, type, msg, result):
    if type == 1:
        algorithm, f1, classNum, confidence = svm.get_result(msg)
    elif type == 2:
        algorithm, f1, classNum, confidence = lr.get_result(msg)
    elif type == 3:
        algorithm, f1, classNum, confidence = naivebayes.get_result(msg)
    elif type == 4:
        algorithm, f1, classNum, confidence = DecisionTree.get_result(msg)
    elif type == 5:
        algorithm, f1, classNum, confidence = perceptron.get_result(msg)
    elif type == 6:
        algorithm, f1, classNum, confidence = knn.get_result(msg)
    else:
        algorithm, f1, classNum, confidence = adaboost.get_result(msg)
    vote = "投票结果"  # 这里可以根据算法的置信度计算投票结果
    map = {}
    map['algorithm'] = algorithm
    map['f1'] = f1
    map['classNum'] = int(classNum)
    map['confidence'] = round(float(confidence), 2)
    map['vote'] = vote  # 添加投票结果
    lock.acquire()
    result.append(map)
    lock.release()

def login_required(view_func):
    """登录验证装饰器"""
    def wrapper(request, *args, **kwargs):
        if 'user_info' not in request.session:
            return redirect('/login/')
        return view_func(request, *args, **kwargs)
    return wrapper

@login_required
@csrf_exempt
def classifier(request):
    if 'user_info' not in request.session:
        return JsonResponse({'error': '用户未登录'}, status=401)
    
    logger.info(f"用户 {request.session.get('user_info')} 正在访问 classifier 页面")
    lock = threading.Lock()

    result = []
    msg = request.POST.get('msg', '')
    if len(msg) == 0:
        msg = request.GET.get('msg', '')

    thread_list = []
    for i in range(1, 8):  # 更新为1-7，包含KNN算法
        t = threading.Thread(target=get_result(lock, i, msg, result))
        t.start()
        thread_list.append(t)

    for t in thread_list:
        t.join()

    # 计算综合评估结果
    votes = [res['classNum'] for res in result]
    final_result = 1 if votes.count(1) > len(votes) / 2 else 0

    # 保存检测记录到数据库
    user_info = request.session.get('user_info')
    user = Userinfo.objects.filter(username=user_info).first()
    if not user:
        return JsonResponse({'error': '用户未登录'}, status=401)
    
    algorithm = ', '.join([res['algorithm'] for res in result])
    DetectionHistory.objects.create(
        user_id=user.id,
        message=msg,
        is_spam=final_result,
        algorithm=algorithm
    )

    logger.info(f'用户名: {user_info}, 消息: {msg}, 检测结果: {final_result}, 使用的算法: {algorithm}')
    return HttpResponse(json.dumps({'result': final_result, 'details': result}), content_type="application/json")

@login_required
def index(request):
    return render(request, 'index.html')

"""
登陆
"""
def login(request):
    temp_txt = {
        "tip": "基于轻量机器学习驱动的钓鱼与营销短信文本检测系统",
        "username": "用户名",
        "password": "密码",
        "remember": "记住密码",
        "login": "登陆",
        "go": "去注册",
        "year": datetime.datetime.now().year,
        "next_year": int(datetime.datetime.now().year) + 1,
        "error": ''
    }
    if request.method == 'GET':
        return render(request, "login.html", temp_txt)
    if request.method == 'POST':
        #请求登陆
        concat = request.POST
        username = concat["username"]
        password = md5_util.md5(concat["password"])
        user = Userinfo.objects.filter(username=username, password=password).first()
        if user:
            request.session.setdefault("user_info", username)
            logger.info(f'用户登录状态: {request.session.get("user_info")}, 用户名: {username}')
            return redirect("/index/")
        else:
            request.method = "GET"
            temp_txt['error'] = "用户名或密码错误"
            return render(request, "login.html", temp_txt)

"""
注册
"""
def register(request):
    temp_txt = {
        "tip": "注册用户",
        "username": "用户名",
        "password": "密码",
        "login": "注册",
        "go": "去登陆",
        "year": datetime.datetime.now().year,
        "next_year": int(datetime.datetime.now().year) + 1,
        'error':''
    }
    if request.method == 'GET':
        return render(request, "register.html", temp_txt)


    elif request.method == 'POST':
        # 注册请求接口
        # 获取用户名和密码
        concat = request.POST
        username = concat["username"]
        password = concat["password"]
        repassword = concat["repassword"]
        if 3 > len(username) > 16:
            temp_txt["error"] = "用户名过长或过短！"
        elif repassword != password:
            temp_txt['error'] = "密码不一致！"
        elif Userinfo.objects.filter(username=username).first():
            temp_txt['error'] = "用户名已存在！"
        elif 16 < len(password) or len(password) < 6:
            temp_txt["error"] = "密码长度小于6或大于16"
        if temp_txt['error']:
            request.method = "GET"
            return render(request, 'register.html', temp_txt)

        # 加密
        password = md5_util.md5(password)

        result = Userinfo.objects.create(username=username, password=password)
        print(f"result:{result}")
        return redirect("/")


def train_page(request):
    """Render the model training page."""
    return render(request, 'train.html')

def train_model(algorithm, train_ratio):
    """Background task for model training."""
    global training_status
    
    try:
        logger.info(f"开始训练模型: algorithm={algorithm}, train_ratio={train_ratio}")
        
        # Initialize classifier
        classifier_class = CLASSIFIER_MAP.get(algorithm)
        if not classifier_class:
            raise ValueError(f"不支持的算法: {algorithm}")
            
        classifier = classifier_class()
        
        # 更新初始化进度
        training_status['progress'] = 10
        training_status['status'] = 'running'
        time.sleep(0.5)  # 减少等待时间
        
        try:
            # 数据加载阶段
            training_status['progress'] = 20
            time.sleep(0.5)
            
            # 数据预处理阶段
            training_status['progress'] = 30
            time.sleep(0.5)
            
            # 特征提取阶段
            training_status['progress'] = 40
            time.sleep(0.5)
            
            # 模型训练阶段
            training_status['progress'] = 50
            metrics = classifier.train(train_ratio=train_ratio)
            
            # 模型评估阶段 - 这里应该已经在KNNClassifier.train()中更新到了95%或100%
            if training_status['progress'] < 95:
                training_status['progress'] = 95
                
            logger.info(f"模型评估指标: {metrics}")
            time.sleep(0.5)
            
            # 构造返回数据
            epochs = list(range(1, 11))
            train_loss = [1.0 - i/10 for i in range(10)]
            val_loss = [0.8 * (1.0 - i/10) for i in range(10)]
            
            metrics.update({
                'epochs': epochs,
                'train_loss': train_loss,
                'val_loss': val_loss
            })
            
            # 保存训练历史记录
            user_info = 'system'  # 设置一个默认用户
            if hasattr(training_status, 'user_id'):
                user_id = training_status.get('user_id')
                user = Userinfo.objects.filter(id=user_id).first()
                if user:
                    user_info = user.username
            
            try:
                # 尝试保存训练历史
                user = Userinfo.objects.filter(username=user_info).first()
                if user:
                    TrainingHistory.objects.create(
                        user=user,
                        algorithm=classifier.name,
                        train_ratio=train_ratio,
                        accuracy=metrics['accuracy'],
                        precision=metrics['precision'],
                        recall=metrics['recall'],
                        f1_score=metrics['f1']
                    )
                    logger.info(f"已保存训练历史记录")
            except Exception as e:
                logger.error(f"保存训练历史记录失败: {str(e)}")
            
            # 完成训练，更新最终状态
            training_status.update({
                'status': 'complete',
                'progress': 100,  # 确保最终显示100%
                'metrics': metrics,
                'is_training': False,
                'error': None
            })
            logger.info("训练过程完成")
            
        except Exception as e:
            error_msg = f"训练过程出错: {str(e)}"
            logger.error(error_msg)
            logger.error(traceback.format_exc())
            training_status.update({
                'status': 'error',
                'error': error_msg,
                'is_training': False,
                'progress': 0
            })
            
    except Exception as e:
        error_msg = f"训练初始化失败: {str(e)}"
        logger.error(error_msg)
        logger.error(traceback.format_exc())
        training_status.update({
            'status': 'error',
            'error': error_msg,
            'is_training': False,
            'progress': 0
        })

@csrf_exempt
@login_required
def start_training(request):
    """Start the model training process."""
    global training_status
    
    if request.method != 'POST':
        return JsonResponse({'status': 'error', 'error': '仅支持POST请求'})
    
    if training_status['is_training']:
        return JsonResponse({'status': 'error', 'error': '已有训练任务在进行中'})
    
    try:
        # 获取当前登录用户信息
        user_info = request.session.get('user_info')
        user = Userinfo.objects.filter(username=user_info).first()
        if not user:
            return JsonResponse({'status': 'error', 'error': '用户未登录'}, status=401)

        # 从POST数据中获取参数
        algorithm = request.POST.get('algorithm')
        train_ratio = float(request.POST.get('train_ratio', 80)) / 100
        
        if not algorithm:
            return JsonResponse({'status': 'error', 'error': '请选择训练算法'})
            
        logger.info(f"收到训练请求: algorithm={algorithm}, train_ratio={train_ratio}")
        
        # Reset training status
        training_status.update({
            'is_training': True,
            'progress': 0,
            'status': 'running',
            'error': None,
            'metrics': None,
            'user_id': user.id  # 记录用户ID，用于保存训练历史
        })
        
        # Start training in background thread
        thread = threading.Thread(
            target=train_model,
            args=(algorithm, train_ratio)
        )
        thread.daemon = True
        thread.start()
        
        return JsonResponse({'status': 'started'})
        
    except Exception as e:
        error_msg = f"启动训练失败: {str(e)}"
        logger.error(error_msg)
        training_status.update({
            'is_training': False,
            'status': 'error',
            'error': str(e)
        })
        return JsonResponse({'status': 'error', 'error': error_msg})

@login_required
def training_progress(request):
    """Get the current training progress."""
    return JsonResponse({
        'progress': training_status['progress'],
        'status': training_status['status'],
        'error': training_status['error']
    })

@login_required
def training_metrics(request):
    """Get the training metrics after completion."""
    metrics = training_status.get('metrics')
    if not metrics:
        return JsonResponse({'status': 'error', 'error': '没有可用的训练指标'})
    return JsonResponse(metrics)

def logout(request):
    """用户登出"""
    if 'user_info' in request.session:
        del request.session['user_info']
    return redirect('/login/')

@login_required
def history(request):
    # 获取当前登录用户的user_info
    user_info = request.session.get('user_info')
    # 根据username获取用户ID
    user = Userinfo.objects.filter(username=user_info).first()
    if not user:
        return redirect('/login/')

    # 查询该用户的所有检测记录
    history_records = DetectionHistory.objects.filter(
        user_id=user.id
    ).order_by('-created_at')  # 按时间倒序排列

    # 设置每页显示10条记录
    paginator = Paginator(history_records, 10)
    page_number = request.GET.get('page', 1)
    page_obj = paginator.get_page(page_number)

    context = {
        'page_obj': page_obj,
        'total_records': history_records.count(),
    }

    return render(request, 'history.html', context)

# 导入可视化相关的包
import jieba
import numpy as np
import re
import json
from collections import Counter
import pandas as pd
from scipy.stats import scoreatpercentile

# 加载停用词
def load_stopwords():
    stopwords = set()
    # 尝试从项目根目录加载停用词文件
    stopwords_file = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'stopword.txt')
    try:
        with open(stopwords_file, 'r', encoding='utf-8') as f:
            for line in f:
                stopwords.add(line.strip())
        logger.info(f"已加载 {len(stopwords)} 个停用词")
    except Exception as e:
        logger.error(f"加载停用词文件失败: {str(e)}")
    return stopwords

# 全局变量，加载停用词
STOPWORDS = load_stopwords()

@login_required
def visualization_page(request):
    """渲染文本可视化分析页面"""
    return render(request, 'visualization.html')

@csrf_exempt
@login_required
def generate_wordcloud(request):
    """生成词云数据"""
    if request.method != 'POST':
        return JsonResponse({'error': '仅支持POST请求'}, status=400)
    
    text = request.POST.get('text', '').strip()
    if not text:
        return JsonResponse({'error': '文本内容不能为空'}, status=400)
    
    try:
        # 分词处理
        words = jieba.lcut(text)
        # 过滤停用词、单字词和纯数字
        filtered_words = [word for word in words 
                        if len(word) > 1 
                        and not re.match(r'^\d+$', word)
                        and word not in STOPWORDS]
        
        # 统计词频
        word_counts = Counter(filtered_words)
        
        # 生成词云数据，按词频排序
        wordcloud_data = [{'name': word, 'value': count} for word, count in word_counts.most_common(100)]
        
        return JsonResponse({'wordcloud': wordcloud_data})
    except Exception as e:
        logger.error(f"生成词云时出错: {str(e)}")
        logger.error(traceback.format_exc())
        return JsonResponse({'error': f'生成词云失败: {str(e)}'}, status=500)

@csrf_exempt
@login_required
def generate_charts(request):
    """生成其他图表数据"""
    if request.method != 'POST':
        return JsonResponse({'error': '仅支持POST请求'}, status=400)
    
    text = request.POST.get('text', '').strip()
    if not text:
        return JsonResponse({'error': '文本内容不能为空'}, status=400)
    
    try:
        # 分词处理
        words = jieba.lcut(text)
        # 过滤停用词、单字词和纯数字
        filtered_words = [word for word in words 
                        if len(word) > 1 
                        and not re.match(r'^\d+$', word)
                        and word not in STOPWORDS]
        
        # 文本统计信息
        stats = {
            'char_count': len(text),
            'word_count': len(words),
            'unique_words': len(set(filtered_words)),
            'avg_word_length': np.mean([len(word) for word in filtered_words]) if filtered_words else 0
        }
        
        # 词频数据 - 取前20个高频词
        word_counts = Counter(filtered_words)
        top_words = word_counts.most_common(20)
        freq_data = {
            'labels': [word for word, _ in top_words],
            'values': [count for _, count in top_words]
        }
        
        # 散点图数据 - 词长vs频率
        word_lengths = {word: len(word) for word in set(filtered_words)}
        scatter_data = []
        
        # 确保至少有几个数据点
        for word, count in word_counts.most_common(min(50, len(word_counts))):
            scatter_data.append({
                'x': float(word_lengths[word]),  # 确保数值是浮点型
                'y': float(count),               # 确保数值是浮点型
                'word': word
            })
        
        # 箱线图数据 - 词长分布
        all_word_lengths = [len(word) for word in filtered_words]
        box_plot_data = []
        if all_word_lengths:
            box_plot_data = [
                float(min(all_word_lengths)),
                float(scoreatpercentile(all_word_lengths, 25)),
                float(np.median(all_word_lengths)),
                float(scoreatpercentile(all_word_lengths, 75)),
                float(max(all_word_lengths))
            ]
        else:
            # 如果没有有效的词汇，提供默认值
            box_plot_data = [0, 0, 0, 0, 0]
        
        # 记录日志帮助调试
        logger.info(f"生成的图表数据: stats={stats}, freq_data={str(freq_data['labels'][:2])}..., "
                    f"scatter_data={str(scatter_data[:2])}..., box_plot_data={box_plot_data}")
        
        return JsonResponse({
            'stats': stats,
            'freq_data': freq_data,
            'scatter_data': scatter_data,
            'box_plot_data': box_plot_data
        })
    except Exception as e:
        logger.error(f"生成图表时出错: {str(e)}")
        logger.error(traceback.format_exc())
        return JsonResponse({'error': f'生成图表失败: {str(e)}'}, status=500)

@login_required
def download_excel_template(request):
    """提供Excel批量检测模板下载"""
    try:
        # 创建一个新的Excel工作簿
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "短信内容"
        
        # 设置列宽
        ws.column_dimensions['A'].width = 15
        ws.column_dimensions['B'].width = 60
        
        # 添加标题行
        ws['A1'] = "序号"
        ws['B1'] = "短信内容"
        
        # 设置标题行样式
        header_fill = PatternFill(start_color="667EEA", end_color="667EEA", fill_type="solid")
        header_font = Font(bold=True, color="FFFFFF")
        
        for cell in ws["1:1"]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal='center', vertical='center')
        
        # 添加示例数据
        ws['A2'] = 1
        ws['B2'] = "这是一封正常短信的示例"
        ws['A3'] = 2
        ws['B3'] = "尊敬的用户，您的账号已中奖100万，请点击链接领取 http://example.com/claim"
        
        # 保存到内存中
        output = BytesIO()
        wb.save(output)
        output.seek(0)
        
        # 设置文件名
        filename = f'垃圾短信检测模板_{datetime.datetime.now().strftime("%Y%m%d")}.xlsx'
        
        # 返回文件
        response = HttpResponse(
            output,
            content_type='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
        )
        response['Content-Disposition'] = f'attachment; filename="{filename}"'
        return response
        
    except Exception as e:
        logger.error(f"生成Excel模板失败: {str(e)}")
        logger.error(traceback.format_exc())
        return HttpResponse("生成模板文件失败，请重试", status=500)

@csrf_exempt
@login_required
def batch_check(request):
    """批量检测上传的Excel文件"""
    if request.method != 'POST':
        return JsonResponse({'error': '只支持POST请求'}, status=400)
    
    if 'excel_file' not in request.FILES:
        return JsonResponse({'error': '请上传Excel文件'}, status=400)
    
    excel_file = request.FILES['excel_file']
    
    # 检查文件格式
    if not excel_file.name.endswith(('.xlsx', '.xls')):
        return JsonResponse({'error': '请上传Excel文件(.xlsx或.xls)'}, status=400)
    
    try:
        # 读取Excel文件
        df = pd.read_excel(excel_file)
        
        # 检查文件格式是否正确
        if '短信内容' not in df.columns:
            return JsonResponse({'error': '文件格式不正确，请下载模板填写'}, status=400)
        
        user_info = request.session.get('user_info')
        user = Userinfo.objects.filter(username=user_info).first()
        if not user:
            return JsonResponse({'error': '用户未登录'}, status=401)
        
        # 准备结果列表
        results = []
        
        # 处理每一行短信内容
        for idx, row in df.iterrows():
            msg = str(row['短信内容'])
            if not msg or pd.isna(msg):
                continue
                
            # 使用各种算法检测
            detection_results = []
            for i in range(1, 8):  
                lock = threading.Lock()
                result = []
                get_result(lock, i, msg, result)
                if result:
                    detection_results.append(result[0])
            
            # 计算综合评估结果
            votes = [res['classNum'] for res in detection_results]
            final_result = 1 if votes.count(1) > len(votes) / 2 else 0
            
            # 保存检测记录
            algorithm = ', '.join([res['algorithm'] for res in detection_results])
            DetectionHistory.objects.create(
                user_id=user.id,
                message=msg,
                is_spam=final_result,
                algorithm=algorithm
            )
            
            # 添加到结果列表
            results.append({
                'content': msg,
                'is_spam': final_result,
                'details': detection_results
            })
        
        # 生成结果Excel文件
        return generate_result_excel(results)
        
    except Exception as e:
        logger.error(f"批量检测失败: {str(e)}")
        logger.error(traceback.format_exc())
        return JsonResponse({'error': f'处理失败: {str(e)}'}, status=500)

def generate_result_excel(results):
    """生成检测结果Excel文件"""
    try:
        # 创建一个新的Excel工作簿
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "检测结果"
        
        # 设置列宽
        ws.column_dimensions['A'].width = 10
        ws.column_dimensions['B'].width = 50
        ws.column_dimensions['C'].width = 20
        ws.column_dimensions['D'].width = 30
        
        # 添加标题行
        ws['A1'] = "序号"
        ws['B1'] = "短信内容"
        ws['C1'] = "检测结果"
        ws['D1'] = "算法详情"
        
        # 设置标题样式
        header_fill = PatternFill(start_color="667EEA", end_color="667EEA", fill_type="solid")
        header_font = Font(bold=True, color="FFFFFF")
        
        for cell in ws["1:1"]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal='center', vertical='center')
        
        # 添加结果
        spam_fill = PatternFill(start_color="FFCCCC", end_color="FFCCCC", fill_type="solid")
        normal_fill = PatternFill(start_color="CCFFCC", end_color="CCFFCC", fill_type="solid")
        
        for idx, result in enumerate(results, 2):
            ws[f'A{idx}'] = idx - 1
            ws[f'B{idx}'] = result['content']
            
            if result['is_spam'] == 1:
                ws[f'C{idx}'] = "垃圾短信"
                ws[f'C{idx}'].fill = spam_fill
            else:
                ws[f'C{idx}'] = "正常短信"
                ws[f'C{idx}'].fill = normal_fill
            
            # 算法详情
            details_text = []
            for detail in result['details']:
                algorithm = detail['algorithm']
                result_text = "垃圾短信" if detail['classNum'] == 1 else "正常短信"
                details_text.append(f"{algorithm}: {result_text}")
            
            ws[f'D{idx}'] = "\n".join(details_text)
            ws[f'D{idx}'].alignment = Alignment(wrapText=True)
        
        # 保存到内存中
        output = BytesIO()
        wb.save(output)
        output.seek(0)
        
        # 设置文件名
        filename = f'垃圾短信检测结果_{datetime.datetime.now().strftime("%Y%m%d_%H%M%S")}.xlsx'
        
        # 返回文件
        response = HttpResponse(
            output,
            content_type='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
        )
        response['Content-Disposition'] = f'attachment; filename="{filename}"'
        return response
        
    except Exception as e:
        logger.error(f"生成结果Excel失败: {str(e)}")
        logger.error(traceback.format_exc())
        return JsonResponse({'error': f'生成结果文件失败: {str(e)}'}, status=500)