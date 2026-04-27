from django.db import models

# Create your models here.


class Userinfo(models.Model):
    id = models.BigAutoField(primary_key=True)
    username = models.CharField(max_length=32)
    password = models.CharField(max_length=64)

class DetectionHistory(models.Model):
    user_id = models.IntegerField()
    message = models.TextField()
    is_spam = models.BooleanField()
    algorithm = models.CharField(max_length=255)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = 'detection_history'
        ordering = ['-created_at']

class TrainingHistory(models.Model):
    """Model training history records."""
    user = models.ForeignKey(Userinfo, on_delete=models.CASCADE)
    algorithm = models.CharField(max_length=50)
    train_ratio = models.FloatField()
    accuracy = models.FloatField()
    precision = models.FloatField()
    recall = models.FloatField()
    f1_score = models.FloatField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = 'training_history'
        ordering = ['-created_at']
