import torch
import torch.nn as nn
import torch.nn.functional as F
from utils import Accuracy, AverageMeter, Hook
from baseDistiller import BaseDistiller

class EntropyWeightedDistiller(BaseDistiller):
    def __init__(self, alpha, studentLayers=[-2], teacherLayers=[-2]):
        super(EntropyWeightedDistiller, self).__init__()
        
        self.alpha = alpha
        self.studentLayers = studentLayers
        self.teacherLayers = teacherLayers
        self.n_layers = len(studentLayers)
        
      
        self.studentHooks = [Hook() for _ in range(self.n_layers)]
        self.teacherHooks = [Hook() for _ in range(self.n_layers)]
        
        # لایه‌های تطبیق‌دهنده برای هماهنگ‌سازی ابعاد
        self.projectors = nn.ModuleList()
        for _ in range(self.n_layers):
            # این لایه‌ها بعداً با ابعاد واقعی ساخته می‌شوند
            self.projectors.append(None)
    
    def _build_projector(self, student_act, teacher_act):
        """ساخت لایه‌ی تطبیق‌دهنده بر اساس ابعاد ورودی"""
        s_shape = student_act.shape
        t_shape = teacher_act.shape
        
        # اگر ابعاد یکسان هستند، نیازی به پروجکشن نیست
        if s_shape == t_shape:
            return nn.Identity()
        
        # اگر فقط تعداد کانال‌ها متفاوت است، از Conv2d 1x1 استفاده می‌کنیم
        if s_shape[2:] == t_shape[2:]:  # ارتفاع و عرض یکسان
            return nn.Conv2d(s_shape[1], t_shape[1], kernel_size=1)
        
        # اگر ارتفاع و عرض هم متفاوت است، از AdaptiveAvgPool2d + Conv2d استفاده می‌کنیم
        return nn.Sequential(
            nn.AdaptiveAvgPool2d(t_shape[2:]),
            nn.Conv2d(s_shape[1], t_shape[1], kernel_size=1)
        )
    
    def _entropy(self, x):
        flattened = x.view(x.size(0), -1)
        probs = F.softmax(flattened, dim=1)
        entropy_per_sample = -torch.sum(probs * torch.log(probs + 1e-9), dim=1)
        return entropy_per_sample.mean()
    
    def _layer_weights(self, teacher_activations):
        entropies = [self._entropy(act) for act in teacher_activations]
        total = sum(entropies)
        if total == 0:
            weights = [1.0 / self.n_layers for _ in range(self.n_layers)]
        else:
            weights = [e / total for e in entropies]
        return weights
    
    def train_step(self, student, teacher, dataloader, optimizer, objective, distillObjective, OneHot=False):
        student.train()
        teacher.eval()
        
      
        for i in range(self.n_layers):
            if not self.studentHooks[i].hooked():
                self._setHook(self.studentHooks[i], student, self.studentLayers[i])
            if not self.teacherHooks[i].hooked():
                self._setHook(self.teacherHooks[i], teacher, self.teacherLayers[i])
        
        device = next(student.parameters()).device
        accuracy = Accuracy(OH=OneHot)
        lossMeter = AverageMeter()
        accMeter = AverageMeter()
        
        # برای هر بچ، پروجکشن‌ها را می‌سازیم
        first_batch = True
        
        for _, (data, target) in enumerate(dataloader):
            data, target = data.to(device), target.to(device)
            
            
            sLogits = student(data)
            tLogits = teacher(data).detach()
            
           
            sActs = [hook.val() for hook in self.studentHooks]
            tActs = [hook.val() for hook in self.teacherHooks]
            
          
            if first_batch:
                for i in range(self.n_layers):
                    if self.projectors[i] is None:
                        self.projectors[i] = self._build_projector(sActs[i], tActs[i]).to(device)
                first_batch = False
            
            
            weights = self._layer_weights(tActs)
            
         
            weighted_distill_loss = 0
            for w, s_act, t_act, proj in zip(weights, sActs, tActs, self.projectors):
                # اعمال پروجکشن روی شاگرد
                s_projected = proj(s_act)
                # خطای MSE بین ویژگی‌های شاگرد (پروجکت شده) و استاد
                layer_loss = F.mse_loss(s_projected, t_act)
                weighted_distill_loss += w * layer_loss
            
          
            hard_loss = objective(F.log_softmax(sLogits, dim=1), target)
            
            optimizer.zero_grad()
            batchLoss = (1 - self.alpha) * weighted_distill_loss + self.alpha * hard_loss
            
            batchLoss.backward()
            optimizer.step()
            
            
            lossMeter.update(batchLoss.item(), n=len(data))
            accMeter.update(accuracy(F.softmax(sLogits, dim=1), target), n=len(data))
        
        return {'Train/Loss': lossMeter.avg,
                'Train/Accuracy': accMeter.avg}