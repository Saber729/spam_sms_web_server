from django.conf.urls import url
from django.contrib import admin
from wdm_web_server import views
from django.urls import path

urlpatterns = [
    url(r'^admin/', admin.site.urls),
    url(r'^register/$', views.register, name='register'),
    url(r'^login/$', views.login, name='login'),
    url(r'^logout/$', views.logout, name='logout'),
    url(r'^index/$', views.index, name='index'),
    url(r'^$', views.login),
    path('index/', views.index, name='index'),
    path('classifier/', views.classifier, name='classifier'),
    path('classifier', views.classifier, name='classifier_no_slash'),
    path('train/', views.train_page, name='train_page'),
    path('api/start_training/', views.start_training, name='start_training'),
    path('api/training_progress/', views.training_progress, name='training_progress'),
    path('api/training_metrics/', views.training_metrics, name='training_metrics'),
    path('history/', views.history, name='history'),
    path('visualization/', views.visualization_page, name='visualization_page'),
    path('api/generate_wordcloud/', views.generate_wordcloud, name='generate_wordcloud'),
    path('api/generate_charts/', views.generate_charts, name='generate_charts'),
    
    # 添加Excel批量检测相关路由
    path('download_excel_template/', views.download_excel_template, name='download_excel_template'),
    path('batch_check/', views.batch_check, name='batch_check'),
]
