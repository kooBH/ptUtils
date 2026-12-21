import torch
import torch.nn as nn
import torch.nn.functional as F
import librosa
import numpy as np
from torch import Tensor
 

EPS=1e-7

from torch.autograd import Function

def as_module(func):
    """
    Decorator to convert a function into an nn.Module factory.
    """
    class Wrapped(nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.kwargs = kwargs
        def forward(self, *args, **kwargs):
            # Combine init-time kwargs and forward-time kwargs
            merged = {**self.kwargs, **kwargs}
            return func(*args, **merged)
    return Wrapped

def calulate_window(window_size, hop_length, norm=True):
    window = torch.zeros(window_size)
    denom = window_size // hop_length
    if norm: 
        if denom == 4 : 
            for i in range(window_size):
                window[i] = torch.sin(torch.tensor(3.14159265358979323846 * (i + 0.5) / window_size))
            tmp = 0
            for i in range(window_size) :
                tmp += window[i] * window[i]
            tmp /= window_size/4
            tmp = torch.sqrt(tmp)
            for i in range(window_size) :
                window[i] /= tmp
        elif denom == 2 :
        # sine window for 50% overlap
            for i in range(window_size) :
                window[i] = torch.sin(torch.pi * torch.tensor((i+0.5) / window_size))
    else :
        window = torch.hann_window(window_size)
    return window

class SpecLoss(nn.Module):
    def __init__(self, n_fft,n_hop):
        super().__init__()
        self.n_fft = n_fft
        self.n_hop = n_hop
        self.window = calulate_window(n_fft,n_hop,True)

    def Analysis(self, x):
        return torch.stft(x, self.n_fft, hop_length=self.n_hop, window=self.window.to(x.device), return_complex=True, center=False)

    def forward(self, *args, **kwargs):
        raise NotImplementedError()


class angle(Function):
    """Similar to torch.angle but robustify the gradient for zero magnitude."""

    @staticmethod
    def forward(ctx, x: torch.Tensor):
        ctx.save_for_backward(x)
        return torch.atan2(x.imag, x.real)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        (x,) = ctx.saved_tensors
        grad_inv = grad / (x.real.square() + x.imag.square()).clamp_min_(1e-10)
        return torch.view_as_complex(torch.stack((-x.imag * grad_inv, x.real * grad_inv), dim=-1))

"""
SI-SDR(Scale Invariant Source-to-Distortion Ratio)
== SI-SNR
(2019,ICASSP)SDR – Half-baked or Well Done?
https://ieeexplore.ieee.org/abstract/document/8683855

Based on https://github.com/sigsep/bsseval/issues/3
"""
def SISDRLoss(output, target):
    # scaling factor 
    alpha =  torch.mul(output,target)/torch.sum(target**2)

    numer =  torch.sum((alpha*target)**2)
    denom =  torch.sum((output-alpha*target)**2)
    #dB scale
    sdr = 20*torch.log10(numer/denom)

    return -sdr

# mSDR == CosineSimilarity
# mSDR is not Scale Invariant
def mSDRLoss(output,target, eps=1e-7):
    # Modified SDR loss, <x, x`> / (||x|| * ||x`||) : L2 Norm.
    # Original SDR Loss: <x, x`>**2 / <x`, x`> (== ||x`||**2)
    #  > Maximize Correlation while producing minimum energy output.
    #xx = torch.dot(output,output)
    #xy = torch.dot(output,target)

    #return xx/(xy**2)
    correlation = torch.sum(target * output, dim=1)
    energies = torch.norm(target, p=2, dim=1) * torch.norm(output, p=2, dim=1)

    return torch.mean(-(correlation / (energies + eps)))

@as_module
def wSDRLoss(output,noisy,target,alpha=0.01,inSTFT=True,eps=2e-7):
        noise = noisy - target
        noise_est = noisy - output

        if alpha == -1 : 
            alpha = torch.sum(torch.pow(target,2)) / (torch.sum(torch.pow(target,2)) + torch.sum(torch.pow(noise,2))+ eps)
        wSDR = alpha * mSDRLoss(output,target,eps=eps) + (1-alpha)*mSDRLoss(noise_est,noise,eps=eps)
        return wSDR

def SDR(output,target, eps=2e-7):
    xy = torch.diag(output @ target.t())
    yy = torch.diag(target @ target.t())
    xx = torch.diag(output @ output.t())

    SDR = xy**2/ (yy*xx - xy**2 )
    return torch.mean(SDR)

def iSDRLoss(output,target, eps=2e-7):
    sdr = SDR(output,target,eps)
    return 1/sdr

def logSDRLoss(output,target, eps=2e-7):
    return SDR(output,target,eps)

class wMSELoss(nn.Module) : 
    def __init__(self, alpha=0.99):
        super(wMSELoss, self).__init__()
        self.alpha = alpha

    def forward(self, output, target):
        s_mag = torch.abs(target)
        s_hat_mag = torch.abs(output)

        # scale
        s_mag= torch.log10(1+s_mag)
        s_hat_mag= torch.log10(1+s_hat_mag)
    
        s_mag = s_mag/torch.max(s_mag)
        s_hat_mag = s_hat_mag/torch.max(s_hat_mag)

        d = s_mag - s_hat_mag

        return torch.mean(self.alpha*(d + d.abs())/2 + (1-self.alpha) * (d-d.abs()).abs()/2)


class mwMSELoss(nn.Module):
    def __init__(self, alpha=0.99, eps=1e-7, sr=16000, n_fft=512, n_mels=40, n_hop=None, device="cuda:0"):
        super(mwMSELoss, self).__init__()
        self.alpha = alpha
        self.eps = eps
        self.sr = sr
        self.n_fft = n_fft
        # torch.stft's default hop is n_fft//4, which is what this loss used
        # before n_hop existed -- keep that as the default.
        self.n_hop = n_fft//4 if n_hop is None else n_hop
        self.device = device

        mel_basis = librosa.filters.mel(sr=sr, n_fft=n_fft,n_mels=n_mels)
        mel_basis = torch.from_numpy(mel_basis)
        mel_basis = mel_basis.to(device)
        self.register_buffer("mel_basis", mel_basis)

        hann = torch.hann_window(n_fft,device=device)
        self.register_buffer("hann", hann)

    def forward(self, output, target):
        """
            Mel-domain Weighted Error
            output : STFT [B,L]
            target : STFT [B,L]
        """
        output = torch.stft(output, self.n_fft, hop_length=self.n_hop, window=self.hann,return_complex=True)
        target = torch.stft(target, self.n_fft, hop_length=self.n_hop, window=self.hann,return_complex=True)

        # ERROR : weight becomes NAN
        # --> torch backpropagation weight clipping on 'sqrt'
        #    --> omitted 'sqrt'
        #s_mag = torch.sqrt(target[:,:,:,0]**2 + target[:,:,:,1]**2)
        #s_hat_mag = torch.sqrt(output[:,:,:,0]**2 + output[:,:,:,1]**2)

        # add eps due to 'MmBackward nan' error in gradient
        s_hat_mag = torch.abs(output) + self.eps
        s_mag = torch.abs(target) + self.eps

        # scale
        s_mag= torch.log10(1+s_mag)
        s_hat_mag= torch.log10(1+s_hat_mag)

        # mel
        s = torch.matmul(self.mel_basis,s_mag)
        s_hat = torch.matmul(self.mel_basis,s_hat_mag)

        # Batch Norm
        s_mag = s_mag/torch.max(s_mag)
        s_hat_mag = s_hat_mag/torch.max(s_hat_mag)

        d = s - s_hat

        # s >= s_Hat
        # -> mwMSE = torch.mean(alpha*d)
        # else 
        # -> mwMSE = torch.mean((1-alpha)*d)

        mwMSE = torch.mean(self.alpha *(d + d.abs())/2 + (1-self.alpha) * (d-d.abs()).abs()/2)

        return  mwMSE


class MultiscalemwMSELoss(nn.Module):
    """Multi-scale ``mwMSELoss`` : one mel-weighted error per STFT resolution.

    Same pattern as ``MultiscaleCosSDRLoss`` / ``MultiscaleSpectrogramLoss`` --
    the base loss is evaluated at several window sizes and the results are
    averaged. A single ``n_fft`` fixes one time/frequency trade-off; short
    windows resolve onsets and transients, long windows resolve pitch harmonics,
    so the sum supervises both.

    Note the mel filterbank depends on ``n_fft``, so each scale carries its own
    basis (one ``mwMSELoss`` submodule per scale) rather than sharing one.

    Args:
        chunk_sizes (list[int]): ``n_fft`` per scale (largest first, by convention).
        alpha (float): asymmetry of the weighted error, as in ``mwMSELoss``
                    (over-estimation vs. under-estimation).
        n_mels (int | list[int]): mel bands, shared or one per scale. Must not
                    exceed the number of FFT bins (``n_fft//2 + 1``) -- a short
                    window cannot support many narrow low-frequency bands, and
                    librosa silently returns all-zero (dead) filters instead.
        overlap (float): hop as a fraction of the window, matching the
                    ``SpectrogramLoss`` convention (0.25 -> hop = n_fft//4, the
                    single-scale ``mwMSELoss`` default).
        weight (list[float]): optional per-scale weight; defaults to uniform.
        reduction (callable): applied to the stacked per-scale losses.
    """
    def __init__(self, chunk_sizes=[1024, 512, 256], alpha=0.99, eps=1e-7, sr=16000,
                 n_mels=40, overlap=0.25, weight=None, reduction=torch.mean,
                 device="cuda:0", **kwargs):
        super(MultiscalemwMSELoss, self).__init__()
        self.chunk_sizes = list(chunk_sizes)
        n_scale = len(self.chunk_sizes)

        # not isinstance(...,list) : hydra hands over an omegaconf ListConfig
        if isinstance(n_mels, int):
            mels = [n_mels] * n_scale
        else:
            mels = [int(m) for m in n_mels]
            if len(mels) != n_scale:
                raise ValueError("n_mels must be an int or one value per scale : got {} for {} scales".format(len(mels), n_scale))

        for n_fft, n_mel in zip(self.chunk_sizes, mels):
            if n_mel > n_fft//2 + 1:
                raise ValueError("n_mels={} exceeds the {} FFT bins of n_fft={} : the mel basis would contain empty filters".format(n_mel, n_fft//2 + 1, n_fft))

        self.losses = nn.ModuleList([
            mwMSELoss(alpha=alpha, eps=eps, sr=sr, n_fft=n_fft, n_mels=n_mel,
                      n_hop=max(1, int(n_fft*overlap)), device=device)
            for n_fft, n_mel in zip(self.chunk_sizes, mels)
        ])

        if weight is None:
            weight = [1.0] * n_scale
        else:
            weight = [float(w) for w in weight]
            if len(weight) != n_scale:
                raise ValueError("weight must have one value per scale : got {} for {} scales".format(len(weight), n_scale))
        self.register_buffer("weight", torch.tensor(weight, dtype=torch.float32))

        self.reduction = reduction

    def forward(self, output, target):
        """
            output : [B,L] time domain audio
            target : [B,L] time domain audio
        """
        loss_per_scale = torch.stack([loss(output, target) for loss in self.losses])
        return self.reduction(loss_per_scale * self.weight.to(loss_per_scale.device))

"""
weighted-SDR loss
"""
class CosSDRLossSegment(nn.Module):
    """
    It's a cosine similarity between predicted and clean signal
        loss = - <y_true, y_pred> / (||y_true|| * ||y_pred||)
    This loss function is always bounded between -1 and 1
    Ref: https://openreview.net/pdf?id=SkeRTsAcYm
    Hyeong-Seok Choi et al., Phase-aware Speech Enhancement with Deep Complex U-Net,
    """
    def __init__(self, reduction=torch.mean):
        super(CosSDRLossSegment, self).__init__()
        self.reduction = reduction

    def forward(self, output, target):
        num = torch.sum(target * output, dim=-1)
        den = torch.norm(target, dim=-1) * torch.norm(output, dim=-1)
        loss_per_element = -num / (den + EPS)
        loss = self.reduction(loss_per_element)
        return loss

class CosSDRLoss(nn.Module):
    def __init__(self, reduction=torch.mean):
        super(CosSDRLoss, self).__init__()
        self.segment_loss = CosSDRLossSegment(nn.Identity())
        self.reduction = reduction

    def forward(self, output, target, chunk_size=1024):
        # Non-divisible lengths used to be handled by truncating the remainder,
        # which left the signal tail unsupervised at every scale (T=48000 -> the
        # last 384 samples were invisible to ALL chunk sizes). v90 exploited
        # this: a huge burst in the blind tail decorrelated the output streams
        # for free. Instead, cover the remainder with one extra chunk taken
        # from the end (a few samples get weighted twice — harmless).
        T = output.shape[-1]
        if T < chunk_size:
            out_chunks = output.unsqueeze(1)
            trg_chunks = target.unsqueeze(1)
        else:
            n_full = T // chunk_size
            out_chunks = torch.reshape(output[..., : n_full * chunk_size],
                                       [output.shape[0], -1, chunk_size])
            trg_chunks = torch.reshape(target[..., : n_full * chunk_size],
                                       [target.shape[0], -1, chunk_size])
            if T % chunk_size != 0:
                out_chunks = torch.cat([out_chunks, output[..., -chunk_size:].unsqueeze(1)], dim=1)
                trg_chunks = torch.cat([trg_chunks, target[..., -chunk_size:].unsqueeze(1)], dim=1)

        loss_per_element = torch.mean(
            self.segment_loss(out_chunks, trg_chunks), dim=-1
        )
        loss = self.reduction(loss_per_element)
        return loss

class MultiscaleCosSDRLoss(nn.Module):
    def __init__(self, chunk_sizes, reduction=torch.mean):
        super(MultiscaleCosSDRLoss, self).__init__()
        self.chunk_sizes = chunk_sizes
        self.loss = CosSDRLoss(nn.Identity())
        self.reduction = reduction

    def forward(self, output, target):
        loss_per_scale = [
            self.loss(output, target, cs) for cs in self.chunk_sizes
        ]
        loss_per_element = torch.mean(torch.stack(loss_per_scale), dim=0)
        loss = self.reduction(loss_per_element)
        return loss

class SpectrogramLoss(nn.Module):
    def __init__(self, reduction=torch.mean,overlap=0.25,type_weight = 0, norm_window=False, weight_mag = 1.0, weight_cplx = 1.0, alpha_mag = None):
        super(SpectrogramLoss, self).__init__()
        self.gamma = 0.3
        self.reduction = reduction
        self.type_weight = type_weight
        self.norm_window = norm_window

        self.weight_mag = weight_mag
        self.weight_cplx = weight_cplx

        if overlap == 0.5 : 
            self.denom = 2
        else :
            self.denom = 4

        self.alpha_mag = alpha_mag
        self.windows = {}

    def apply_weight(self, value, nfft):
        # value : [B,F,T]
        if self.type_weight == 0 :
            return value

        nhfft = nfft//2 + 1
        # double weight on high freq
        if self.type_weight == 1 : 
            mid = int(nhfft/2)
            value[:,mid:,:] *= 2
            return value
        
    def forward(self, output, target, chunk_size=1024, out_dict=True):
        if "{}".format(chunk_size) in self.windows.keys() : 
            window = self.windows["{}".format(chunk_size)]
        # Create Window
        else :
            if self.norm_window : 
                window = torch.zeros(chunk_size)
                if self.denom == 4 : 
                    for i in range(chunk_size):
                        window[i] = torch.sin(torch.tensor(3.14159265358979323846 * (i + 0.5) / chunk_size))
                    tmp = 0
                    for i in range(chunk_size) :
                        tmp += window[i] * window[i];
                    tmp /= chunk_size/4;
                    tmp = torch.sqrt(tmp);
                    for i in range(chunk_size) :
                        window[i] /= tmp;
                elif self.denom == 2 :
                    # sine window for 50%overlap
                    for i in range(chunk_size) :
                        window[i] = torch.sin(torch.pi * torch.tensor((i+0.5) / chunk_size));
            else :
                window = torch.hann_window(chunk_size)
                    
            window = window.to(output.device)
            self.windows["{}".format(chunk_size)] = window

        # stft.shape == (batch_size, fft_size, num_chunks)
        stft_output = torch.stft(output, chunk_size, hop_length=chunk_size//self.denom, return_complex=True, center=False,window = window)
        stft_target = torch.stft(target, chunk_size, hop_length=chunk_size//self.denom, return_complex=True, center=False, window = window)

        # clip is needed to avoid nan gradients in the backprop
        mag_output = torch.clip(torch.abs(stft_output), min=EPS)**self.gamma
        mag_target = torch.clip(torch.abs(stft_target), min=EPS)**self.gamma
        if self.alpha_mag is not None :
            d = mag_target - mag_output
            # if mag_target >= mag_output
            #   dist_mag = alpha_mag * d
            # else 
            #   dist_mag = (1-alpha_mag) * d
            dist_mag = self.alpha_mag * (d + d.abs())/2 + (1-self.alpha_mag) * (d-d.abs()).abs()/2
        else : 
            dist_mag = (mag_target - mag_output).abs()

        cplx_output = torch.view_as_real(mag_output*torch.exp(1j*angle.apply(stft_output)))
        cplx_target = torch.view_as_real(mag_target*torch.exp(1j*angle.apply(stft_target)))

        dist_cplx = F.mse_loss(cplx_output, cplx_target)

        distance = self.weight_mag * dist_mag + self.weight_cplx * dist_cplx

        self.apply_weight(distance,chunk_size)

        # average out
        loss_per_chunk = torch.mean(distance**2, dim=1)
        loss_per_element = torch.mean(loss_per_chunk, dim=-1)
        loss = self.reduction(loss_per_element)
        return {"SpectrogramLoss": loss} if out_dict else loss

class MultiscaleSpectrogramLoss(nn.Module):
    def __init__(self, chunk_sizes, reduction=torch.mean,overlap=0.25,type_weight=None,norm_window=False,weight_mag = 1.0, weight_cplx = 1.0, alpha_mag = None,**kwargs):
        super(MultiscaleSpectrogramLoss, self).__init__()
        self.chunk_sizes = chunk_sizes
        self.loss = SpectrogramLoss(nn.Identity(),overlap=overlap,type_weight=type_weight,norm_window=norm_window,weight_mag=weight_mag, weight_cplx=weight_cplx, alpha_mag=alpha_mag)
        self.reduction = reduction
    def forward(self, output, target):
        loss_per_scale = [
            self.loss(output, target, cs, False) for cs in self.chunk_sizes
        ]
        loss_per_element = torch.mean(torch.stack(loss_per_scale), dim=0)
        loss = self.reduction(loss_per_element)
        return  loss

"""
Y. Ai and Z. -H. Ling, "Neural Speech Phase Prediction Based on Parallel Estimation Architecture and Anti-Wrapping Losses," ICASSP 2023 - 2023 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP) , Rhodes Island, Greece, 2023, pp. 1-5, doi: 10.1109/ICASSP49357.2023.10096553.

{f_{AW}}(x) = \left| {x - 2\pi \cdot round\left( {\frac{x}{{2\pi }}} \right)} \right|,x \in \mathbb{R}.

{\mathcal{L}_{IP}} = {\mathbb{E}_{({\mathbf{\hat P}},{\mathbf{P}})}}\overline {{f_{AW}}({\mathbf{\hat P}} - {\mathbf{P}})} 

ERROR::This makes weird behavior for data longer than training data
"""
class AntiWrappingLoss(nn.Module):
    def __init__(self):
        super(AntiWrappingLoss, self).__init__()
    
    def forward(self, output, target, chunk_size=1024, hop_length=None):
        if hop_length is None : 
            hop_length = chunk_size//4

        # stft.shape == (batch_size, fft_size, num_chunks)
        stft_output = torch.stft(output, chunk_size, hop_length=hop_length, return_complex=True, center=False)
        stft_target = torch.stft(target, chunk_size, hop_length=hop_length, return_complex=True, center=False)

        p_hat = torch.angle(stft_output)
        p = torch.angle(stft_target)
    
        # (7)
        error = torch.abs(p_hat - p - 2*torch.pi*torch.round((p_hat-p)/(2*torch.pi)))

        # (8)
        return torch.mean(error)        

class MultiscaleAntiWrappingLoss(nn.Module):
    def __init__(self, chunk_sizes) : 
        super(MultiscaleAntiWrappingLoss, self).__init__()
        self.chunk_sizes = chunk_sizes
        self.loss = AntiWrappingLoss()

    def forward(self, output, target, out_dict=True):
        loss_per_scale = [
            self.loss(output, target, cs) for cs in self.chunk_sizes
        ]
        loss = torch.mean(torch.stack(loss_per_scale), dim=0)
        return loss

class MultiMagnitudeLoss(nn.Module):
    def __init__(self,
                 n_fft=512,
                 weight = [1.0,1.0,1.0],
                 PC_factor=0.3,
                 reduction = torch.mean,
                 **kwargs) :
        super(MultiMagnitudeLoss,self).__init__()
        self.gamma = PC_factor
        self.reduction = reduction
        self.weight = weight
        self.n_fft = n_fft

    def stft_to_db(self, stft_data):
        # STFT 도메인 데이터를 dB로 변환
        magnitude = torch.abs(stft_data)
        db_data = 20 * torch.log10(magnitude + 1e-10)  # 안정성을 위해 작은 값 추가
        return db_data

    # estim : (B,L) time domain audio
    # target :(B,L) time domain audio
    def forward(self, estim, target):
        spec_estim = torch.stft(estim, n_fft = self.n_fft, return_complex=True)
        spec_target = torch.stft(target, n_fft = self.n_fft, return_complex=True)

        mag_estim = torch.abs(spec_estim)
        mag_target = torch.abs(spec_target)

        
        db_target = self.stft_to_db(spec_target)
        max_target = self.stft_to_db(torch.max(mag_target))
        
        m10_mask = db_target >= (max_target - 10)
        m20_mask = (db_target >= (max_target - 20)) & (db_target < (max_target - 10))
        m30_mask = (db_target < (max_target - 20))

        zero_tensor = torch.tensor(1e-13, device=mag_estim.device, dtype=mag_estim.dtype, requires_grad=True)

        m10_estim = torch.where(m10_mask, mag_estim, zero_tensor)
        m20_estim = torch.where(m20_mask, mag_estim, zero_tensor)
        m30_estim = torch.where(m30_mask, mag_estim, zero_tensor)

        m10_target = torch.where(m10_mask, mag_target, zero_tensor)
        m20_target = torch.where(m20_mask, mag_target, zero_tensor)
        m30_target = torch.where(m30_mask, mag_target, zero_tensor)

        m10_dist =  m10_target**self.gamma - m10_estim**self.gamma
        m20_dist =  m20_target**self.gamma - m20_estim**self.gamma
        m30_dist =  m30_target**self.gamma - m30_estim**self.gamma

        m10_loss = self.reduction(torch.mean(m10_dist**2, dim=1)) + 1e-13
        m20_loss = self.reduction(torch.mean(m20_dist**2, dim=1)) + 1e-13
        m30_loss = self.reduction(torch.mean(m30_dist**2, dim=1)) + 1e-13
                             
        #print(f"{m10_loss:.8f} {m20_loss:.8f} {m30_loss:.8f}")
        
        loss = self.weight[0]*m10_loss + self.weight[1]*m20_loss + self.weight[2]*m30_loss
        return loss

"""
SA-SNR
Li, Yihao, Meng Sun, and Xiongwei Zhang. "Scale-aware dual-branch complex convolutional recurrent network for monaural speech enhancement." Computer Speech & Language 86 (2024): 101618.
"""
class SASNRLossSegment(nn.Module):
    def __init__(self, reduction=torch.mean):
        super(SASNRLossSegment, self).__init__()
        self.reduction = reduction

    def forward(self, output, target, out_dict=True):

        # (9)
        denom_s = torch.sum(output*target,dim=-1)
        numer_s = torch.norm(target, dim=-1) * torch.norm(target, dim=-1)
        #scale = (numer_s/denom_s)
        scale = denom_s/(numer_s+EPS)
        s_target = torch.unsqueeze(scale,-1) * target

        # (10)
        e_noise = output - s_target
 
        # (14)
        # Compute norms
        norm_s_target_squared = torch.sum(s_target ** 2, dim=-1)  
        norm_e_noise_squared = torch.sum(e_noise ** 2, dim=-1)  
        norm_predicted = torch.norm(output, dim=-1)  
        norm_target = torch.norm(target, dim=-1) 

        # Scaling factors
        scaling_factor = norm_predicted / (norm_target + EPS)
        min_factor = torch.minimum(scaling_factor, torch.ones_like(scaling_factor))
        max_factor = torch.maximum(scaling_factor, torch.ones_like(scaling_factor))
        scale_term = min_factor / max_factor

        # Compute SA-SNR loss
        ratio = norm_s_target_squared / (norm_e_noise_squared + EPS)  
        loss_per_element = -10 * torch.log10(ratio * scale_term + EPS)  

        loss = self.reduction(loss_per_element)
        return {"SASNRLossSegment": loss} if out_dict else loss

class SASNRLoss(nn.Module):
    def __init__(self, reduction=torch.mean):
        super(SASNRLoss, self).__init__()
        self.segment_loss = SASNRLossSegment(nn.Identity())
        self.reduction = reduction

    def forward(self, output, target, chunk_size=1024, out_dict=True):
        out_chunks = torch.reshape(output, [output.shape[0], -1, chunk_size])
        trg_chunks = torch.reshape(target, [target.shape[0], -1, chunk_size])
        loss_per_element = torch.mean(
            self.segment_loss(out_chunks, trg_chunks, False), dim=-1
        )
        loss = self.reduction(loss_per_element)
        return {"SASNRLoss": loss} if out_dict else loss

class MultiscaleSASNRLoss(nn.Module):
    def __init__(self, chunk_sizes, reduction=torch.mean):
        super(MultiscaleSASNRLoss, self).__init__()
        self.chunk_sizes = chunk_sizes
        self.loss = SASNRLoss(nn.Identity())
        self.reduction = reduction

    def forward(self, output, target, out_dict=True):
        loss_per_scale = [
            self.loss(output, target, cs, False) for cs in self.chunk_sizes
        ]
        loss_per_element = torch.mean(torch.stack(loss_per_scale), dim=0)
        loss = self.reduction(loss_per_element)
        return {"MultiscaleSASNRLoss": loss} if out_dict else loss

################# Multi-Losses

# Mutliscale Loss
class TrunetLoss(nn.Module):
    def __init__(self, frame_size_sdr=[4096, 2048, 1024, 512], frame_size_spec=[1024, 512, 256], overlap=0.25):
        super(TrunetLoss, self).__init__()
        
        self.max_size = max(max(frame_size_sdr), max(frame_size_spec))

        self.sdr_loss = MultiscaleCosSDRLoss(frame_size_sdr)
        self.spc_loss = MultiscaleSpectrogramLoss(frame_size_spec,overlap=overlap)

    def forward(self, outputs, targets, out_dict=False):
        # shape: (batch_size, direct_or_reverberant, num_samples)
        yd = outputs
        td = targets

        if yd.shape[1]% self.max_size != 0:
            yd = yd[..., : -(yd.shape[-1] % self.max_size)]
            td = td[..., : -(td.shape[-1] % self.max_size)]

        # d=direct, r=reverberant; reverb = reverberant - direct
        # fmt: off
        losses = {
            "MultiscaleSpectrogramLoss_Direct":      self.spc_loss(yd, td),
            "MultiscaleCosSDRWavLoss_Direct":        self.sdr_loss(yd, td),
        }
        # fmt: on
        return (
            losses if out_dict else torch.sum(torch.stack([v for v in losses.values()]))
        )

## MutiLoss
class MultiLoss1(nn.Module):
    def __init__(self, 
    frame_size_sdr=[4096, 2048, 1024, 512], 
    frame_size_spec=[1024, 512, 256],
    frame_size_aw=[1024, 512, 256],
    weight_spec = 15,
    weight_sdr = 1,
    weight_aw = 1):
        super(MultiLoss1, self).__init__()
        
        self.max_size = max(max(frame_size_sdr), max(frame_size_spec),max(frame_size_aw))

        self.sdr_loss = MultiscaleCosSDRLoss(frame_size_sdr)
        self.spc_loss = MultiscaleSpectrogramLoss(frame_size_spec)
        self.aw_loss = MultiscaleAntiWrappingLoss(frame_size_aw)

        self.weight_spec = weight_spec
        self.weight_sdr = weight_sdr
        self.weight_aw = weight_aw

    def forward(self, outputs, targets, out_dict=False):
        yd = outputs
        td = targets

        if yd.shape[1]% self.max_size != 0:
            yd = yd[..., : -(yd.shape[-1] % self.max_size)]
            td = td[..., : -(td.shape[-1] % self.max_size)]

        self.losses = {
            "MultiscaleSpectrogramLoss_Direct":      self.weight_spec*self.spc_loss(yd, td),
            "MultiscaleCosSDRWavLoss_Direct":        self.weight_sdr*self.sdr_loss(yd, td, out_dict=False),
            "MultiscaleAntiWrappingLoss_Direct":     self.weight_aw*self.aw_loss(yd, td),
        }

        # fmt: on
        return (
            self.losses if out_dict else torch.sum(torch.stack([v for v in self.losses.values()]))
        )

# Multi-loss 2
class MultiLoss2(nn.Module):
    def __init__(self, frame_size_sdr=[4096, 2048, 1024, 512], frame_size_spec=[1024, 512, 256], overlap=0.25,weight_spec=15,weight_sdr = 1):
        super(MultiLoss2, self).__init__()

        self.weight_spec = weight_spec
        self.weight_sdr = weight_sdr
        
        self.max_size = max(max(frame_size_sdr), max(frame_size_spec))

        self.sdr_loss = MultiscaleCosSDRLoss(frame_size_sdr)
        self.spc_loss = MultiscaleSpectrogramLoss(frame_size_spec,overlap=overlap)

    def forward(self, outputs, targets, out_dict=False):
        # shape: (batch_size, direct_or_reverberant, num_samples)
        yd = outputs
        td = targets

        if yd.shape[1]% self.max_size != 0:
            yd = yd[..., : -(yd.shape[-1] % self.max_size)]
            td = td[..., : -(td.shape[-1] % self.max_size)]

        # d=direct, r=reverberant; reverb = reverberant - direct
        # fmt: off
        losses = {
            "MultiscaleSpectrogramLoss_Direct":      self.weight_spec * self.spc_loss(yd, td),
            "MultiscaleCosSDRWavLoss_Direct":        self.weight_sdr * self.sdr_loss(yd, td, out_dict=False),
        }
        # fmt: on
        return (
            losses if out_dict else torch.sum(torch.stack([v for v in losses.values()]))
        )

# Multi-loss3
class MultiDecibelLoss(nn.Module):
    def __init__(self, 
    frame_size_sdr=[4096, 2048, 1024, 512],
    weight=[1,1,1]
    ):
        super(MultiDecibelLoss, self).__init__()
        
        self.max_size = max(frame_size_sdr)

        self.sdr_loss = MultiscaleCosSDRLoss(frame_size_sdr)
        self.mdb_loss = MultiMagnitudeLoss(weight=weight)

    def forward(self, outputs, targets, out_dict=False):
        # shape: (batch_size, direct_or_reverberant, num_samples)
        yd = outputs
        td = targets

        if yd.shape[1]% self.max_size != 0:
            yd = yd[..., : -(yd.shape[-1] % self.max_size)]
            td = td[..., : -(td.shape[-1] % self.max_size)]

        # d=direct, r=reverberant; reverb = reverberant - direct
        # fmt: off
        losses = {
            "MultiDecibelLoss":      self.mdb_loss(yd, td),
            "MultiscaleCosSDRWavLoss_Direct":        self.sdr_loss(yd, td, out_dict=False),
        }
        # fmt: on
        return (
            losses if out_dict else torch.sum(torch.stack([v for v in losses.values()]))
        )


# Multi-loss 4
class MultiLoss4(nn.Module):
    def __init__(self, frame_size_sdr=[4096, 2048, 1024, 512], frame_size_spec=[1024, 512, 256], overlap=0.25,weight_spec=1, weight_sdr = 1):
        super(MultiLoss4, self).__init__()

        self.weight_spec = weight_spec
        self.weight_sdr = weight_sdr
        
        self.max_size = max(max(frame_size_sdr), max(frame_size_spec))

        self.sdr_loss = MultiscaleSASNRLoss(frame_size_sdr)
        self.spc_loss = MultiscaleSpectrogramLoss(frame_size_spec,overlap=overlap)

    def forward(self, outputs, targets, out_dict=False):
        # shape: (batch_size, direct_or_reverberant, num_samples)
        yd = outputs
        td = targets

        if yd.shape[1]% self.max_size != 0:
            yd = yd[..., : -(yd.shape[-1] % self.max_size)]
            td = td[..., : -(td.shape[-1] % self.max_size)]

        # d=direct, r=reverberant; reverb = reverberant - direct
        # fmt: off
        losses = {
            "MultiscaleSpectrogramLoss_Direct":      self.weight_spec * self.spc_loss(yd, td),
            "MultiscaleSASNRLoss_Direct":        self.weight_sdr * self.sdr_loss(yd, td, out_dict=False),
        }
        # fmt: on
        return (
            losses if out_dict else torch.sum(torch.stack([v for v in losses.values()]))
        )

    
class LevelInvariantNormalizedLoss(nn.Module) : 
    """
    Braun, Sebastian, and Ivan Tashev. "Data augmentation and loss normalization for deep noise suppression." 
    Speech and Computer: 22nd International Conference, SPECOM 2020, 
    St. Petersburg, Russia, October 7–9, 2020, Proceedings 22. Springer International Publishing, 2020.
    """
    def __init__(self,alpha = 0.3, c = 0.3, n_fft = 512):
        super(LevelInvariantNormalizedLoss, self).__init__()
        self.n_fft = n_fft
        self.window = torch.hann_window(n_fft)
        self.alpha = alpha
        self.c = c
        self.MSE = torch.nn.MSELoss()
        
    def forward(self,output,target):
        # Normalize
        
        # STFT
        Y = torch.stft(output,self.n_fft,return_complex=True,center=False,window=self.window.to(output.device))
        S = torch.stft(target,self.n_fft,return_complex=True,center=False,window=self.window.to(output.device))
        
        # Compress
        mag_Y = torch.pow(torch.abs(Y),self.c)
        mag_S = torch.pow(torch.abs(S),self.c)
        
        # Complex
        phase_Y = torch.exp(1j*torch.angle(Y))
        phase_S = torch.exp(1j*torch.angle(S))
        
        # Complex MSE is not implemented
        cL = ((torch.abs(mag_Y*phase_Y - mag_S*phase_S))**2).mean()
        
        mL = self.MSE(mag_Y,mag_S)
        # Loss
        L = self.alpha*cL + (1-self.alpha)*mL
        
        return L


    
### None Speech Loss
class LSNRLoss(nn.Module):
    def __init__(self,n_fft=512,hop_length=256):
        super(LSNRLoss, self).__init__()
        self. n_fft = n_fft
        self.hop_length = hop_length
        self.criterion = nn.MSELoss()

    def forward(self, estim, clean, noisy):
        # estim : [B,T,1]
        # clean : [B,L]
        # noisy : [B,L]
        
        # Cunfold
        clean_seg = clean.unfold(1, self.n_fft, self.hop_length)
        noise = noisy - clean
        noise_seg = noise.unfold(1, self.n_fft, self.hop_length)

        clean_mag = torch.sum(clean_seg**2, dim=2, keepdim=True)
        noise_mag = torch.sum(noise_seg**2,dim=2,keepdim=True)

        clean_dB = 10 * torch.log10(clean_mag + 1e-10)
        noise_dB = 10 * torch.log10(noise_mag + 1e-10)

        lsnr = clean_dB - noise_dB
        lsnr = nn.functional.pad(lsnr, (0,0,1,1), mode='constant', value=0.0)
        lsnr = torch.clamp(lsnr, min=-20.0, max=20.0)
        lsnr = lsnr/20.0

        loss = self.criterion(estim, lsnr)
        return loss



# From https://github.com/dmlguq456/TF_Restormer
class UTMOSLoss(torch.nn.Module):
	def __init__(self, fs, device='cuda'):
		super().__init__()
		# Load UTMOS22 strong model via torch.hub
		self.model = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True)
		self.model.to(device)
		self.model.train()
		self.fs = fs
	
    # target is not used in this loss
	def forward(self, estim, target):
		# Ensure inputs are in the correct shape (batch_size, samples)
		if estim.dim() == 1:
			estim = estim.unsqueeze(0)

		scores = self.model(estim, sr=self.fs)
		
		return -torch.mean(scores)
	
	def mos(self, x):
		# Ensure inputs are in the correct shape (batch_size, samples)
		if x.dim() == 1:
			x = x.unsqueeze(0)
		
		with torch.no_grad():
			scores = self.model(x, sr=self.fs)
		
		return scores
    

"""
Based on https://github.com/aask1357/fastenhancer/

MIT License

Copyright (c) 2025 AHN Sung Hwan

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

class MagMSELoss(SpecLoss):
    """MSE of (optionally power-law compressed) magnitudes.
    compression=0.3 matches the FastEnhancer recipe."""
    def __init__(self, n_fft,n_hop, compression: float = 1.0, eps=1e-7,**kwargs):
        super().__init__(n_fft,n_hop)
        self.compression = compression
        self.eps = eps
    def forward(self, s1: Tensor, s2: Tensor) -> Tensor:
        s1 = self.Analysis(s1)
        s2 = self.Analysis(s2)
        s1 = torch.abs(s1)
        s2 = torch.abs(s2)
        if self.compression != 1.0:
            s1 = s1.clamp(min=self.eps).pow(self.compression)
            s2 = s2.clamp(min=self.eps).pow(self.compression)
        return F.mse_loss(s1, s2)

class ComplexMSELoss(SpecLoss):
    """MSE of (optionally power-law compressed) complex spectra.
    compression=0.3 matches the FastEnhancer recipe."""
    def __init__(self, n_fft, n_hop, compression: float = 1.0, eps=1e-7,**kwargs):
        super().__init__(n_fft,n_hop)
        self.compression = compression
        self.eps = eps

    def forward(self, s1: Tensor, s2: Tensor) -> Tensor:
        s1 = self.Analysis(s1)
        s2 = self.Analysis(s2)
        if self.compression != 1.0:
            s1 = s1 * torch.abs(s1).clamp(min=self.eps).pow(self.compression - 1.0)
            s2 = s2 * torch.abs(s2).clamp(min=self.eps).pow(self.compression - 1.0)
        return F.mse_loss(torch.view_as_real(s1), torch.view_as_real(s2))

class WavL1Loss(nn.Module):
    def __init__(self,**kwargs):
        super().__init__()
    
    def forward(self, wav_hat: Tensor, wav: Tensor) -> Tensor:
        return F.l1_loss(wav_hat, wav)

class ConsistencyLoss(SpecLoss):
    def __init__(
        self, n_fft,n_hop, compression: float = 1.0, eps=1e-7,**kwargs
    ):
        super().__init__(n_fft,n_hop)
        self.compression = compression
        self.eps = eps
    
    def forward(self, estim: Tensor, target: Tensor) -> Tensor:
        estim = self.Analysis(estim)
        target = self.Analysis(target)

        mag_hat = torch.abs(estim).clamp(min=self.eps)
        mag = torch.abs(target).clamp(min=self.eps)

        estim = estim * mag_hat.pow(self.compression - 1.0)
        target = target * mag.pow(self.compression - 1.0)

        loss = F.mse_loss(torch.view_as_real(estim), torch.view_as_real(target))

        return loss
    
import itertools

# Loss wrapper for Permutation Invariant Training (PIT)
class PITLoss(nn.Module):
    def __init__(self, base_loss: nn.Module, max_src: int):
        super().__init__()
        self.base_loss = base_loss
        self.max_src = max_src

        self.perms = list(itertools.permutations(range(self.max_src)))

    def forward(self, estim: Tensor, target: Tensor) -> Tensor:
        """
        Args:
            estim: (Batch, Num_Sources, Features)
            target: (Batch, Num_Sources, Features)
        Returns:
            min_loss: Scalar tensor represented the average PIT loss over the batch.
        """
        batch_size = estim.size(0)
        
        # Holder for losses of all permutations per sample
        # Expected final shape after loop: (Batch, Num_Permutations)
        batch_perm_losses = []
        
        for perm in self.perms:
            permuted_estim = estim[:, perm, :]
            
            source_losses = []
            for i in range(self.max_src):
                # Compute loss for the current source pair
                loss_per_sample = self.base_loss(permuted_estim[:, i], target[:, i])
                
                # Dynamic shape handling for safety (especially when batch_size = 1 or reduction='mean')
                # Force the loss to have at least 1 dimension representing the batch
                if loss_per_sample.dim() == 0:
                    # If base_loss returned a scalar (due to reduction='mean' and batch_size=1),
                    # expand it back to shape (1,) to represent the batch dimension.
                    loss_per_sample = loss_per_sample.unsqueeze(0)
                elif loss_per_sample.dim() > 1:
                    # If features remain, reduce them to sound-level loss per sample
                    loss_per_sample = torch.mean(loss_per_sample, dim=list(range(1, loss_per_sample.dim())))
                
                source_losses.append(loss_per_sample)  # List of (Batch,)
            
            # Average over sources for the current permutation
            # Shape: (Batch,)
            perm_loss = torch.mean(torch.stack(source_losses, dim=0), dim=0)
            batch_perm_losses.append(perm_loss)
            
        # Shape: (Batch, Num_Permutations)
        batch_perm_losses = torch.stack(batch_perm_losses, dim=1)
        
        # Find the minimum loss for EACH sample independently
        # min_losses_per_sample shape: (Batch,)
        min_losses_per_sample, _ = torch.min(batch_perm_losses, dim=1)
        
        # Final objective: average over the batch (Works perfectly for batch_size=1 as well)
        return torch.mean(min_losses_per_sample)


####### ACCDOA #####
def ACCDOA_label(vad,azimuth,elevation,deg=False):
    """Generates ACCDOA (Activity-coupled Cartesian Direction of Arrival) labels.
    Args:
        vad (torch.Tensor): Voice Activity Detection format with shape [B, N, T]
        azimuth (torch.Tensor): Azimuth angle with shape [B, N]
        elevation (torch.Tensor): Elevation angle with shape [B, N]
        deg (bool): set True when azimuth/elevation are in DEGREES. ``DatasetRIR``
                    emits degrees (see ``_azimuth``/``_elevation``), so callers
                    feeding it directly must pass ``deg=True`` -- otherwise the
                    degree values go into cos/sin as radians and the label wraps
                    many times across the target angle range, making the DoA
                    direction unlearnable. Default False preserves the original
                    radian behaviour for existing callers.
    Returns:
        torch.Tensor: ACCDOA labels with shape [B, N, T, 3]
                      The last dimension contains [x, y, z] coordinates.
    """
    if deg:
        azimuth = azimuth * (np.pi / 180.0)
        elevation = elevation * (np.pi / 180.0)

    # 1. Unsqueeze to align with the time dimension (T) of VAD [B, N] -> [B, N, 1]
    azimuth_expanded = azimuth.unsqueeze(-1)
    elevation_expanded = elevation.unsqueeze(-1)

    # 2. Convert Spherical Coordinates to Cartesian Coordinates (Unit Vector)
    # Target shape for each component: [B, N, 1] (will broadcast to [B, N, T] during multiplication)
    x = torch.cos(elevation_expanded) * torch.cos(azimuth_expanded)
    y = torch.cos(elevation_expanded) * torch.sin(azimuth_expanded)
    z = torch.sin(elevation_expanded)

    # 3. Couple Cartesian coordinates with voice activity (VAD)
    # Shape of each component after broadcasting: [B, N, T]
    acc_x = vad * x
    acc_y = vad * y
    acc_z = vad * z

    # 4. Stack along the last dimension to get [B, N, T, 3]
    # This aligns the [x, y, z] vectors at the final axis for each time frame
    acc_doa = torch.stack([acc_x, acc_y, acc_z], dim=-1)
    acc_doa = acc_doa.float() 
    acc_doa.to(vad.device)
    return acc_doa

class PIT_ACCDOALoss(nn.Module):
    def __init__(self, max_src, deg=False):
        super(PIT_ACCDOALoss, self).__init__()
        self.max_src = max_src
        self.deg = deg      # True when the DoA labels are in degrees; see ACCDOA_label
        self.criterion = nn.MSELoss(reduction='none')  # Compute loss per element for PIT
        self.perms = list(itertools.permutations(range(self.max_src)))

    def forward(self, estim, target_vad, target_azimuth, target_elevation):
        """
        Args:
            estim: (Batch, Num_Sources, Time, 3) - Predicted ACCDOA vectors
            target_vad: (Batch, Num_Sources, Time`) - Ground truth VAD. Time dimension may differ from estim, but should be interpolated
            target_azimuth: (Batch, Num_Sources) - Ground truth azimuth angles (radians, or degrees if self.deg)
            target_elevation: (Batch, Num_Sources) - Ground truth elevation angles (radians, or degrees if self.deg)
        Returns:
            loss: Scalar tensor representing the PIT loss over ACCDOA predictions.
        """
        # Generate target ACCDOA labels from VAD and DOA angles
        target_accdoa = ACCDOA_label(target_vad, target_azimuth, target_elevation, deg=self.deg) # [B,N,T,3]

        # Interpolate estimated ACCDOA to match the time dimension of target_vad if necessary
        if estim.shape[2] != target_accdoa.shape[2]:
            target_time = target_accdoa.shape[2]
            target_3 = target_accdoa.shape[3]
            estim = F.interpolate(estim, size=(target_time, target_3), mode='bilinear', align_corners=False)

        b_losses = []
        for perm in self.perms:
            permuted_estim = estim[:, perm, :, :]  # Permute the source dimension
            
            loss_per_source = self.criterion(permuted_estim, target_accdoa)  # Element-wise MSE
            
            loss_per_source = loss_per_source.mean(dim=[1, 2])  # Average over Time and Coordinate
            
            b_losses.append(loss_per_source)  # List of (Batch,) for each permutation
        # Stack losses for all permutations: Shape (Batch, Num_Permutations)
        b_losses = torch.stack(b_losses, dim=1)
        # Find the minimum loss for each sample across permutations: Shape (Batch,)
        min_loss_per_sample, _ = torch.min(b_losses, dim=1)
        # Average over the batch to get the final scalar loss
        return torch.mean(min_loss_per_sample)


class PIT_SplitACCDOALoss(nn.Module):
    r"""ACCDOA loss split into an activity (VAD) term and a localization (DoA) term.

    .. math::
        L_{split} = \alpha \cdot MSE(\|\hat{P}\|, \|P\|)
                  + \beta  \cdot \mathbb{I}_{active} \cdot
                    MSE\left(\frac{\hat{P}}{\|\hat{P}\|}, \frac{P}{\|P\|}\right)

    The plain ACCDOA MSE (``PIT_ACCDOALoss``) mixes both jobs into one target:
    an inactive frame pulls the whole vector to 0, so the direction gradient on
    active frames is scaled by the activity level and silence dominates the
    objective whenever VAD is sparse. Splitting them lets the magnitude branch
    learn VAD and the *unit-vector* branch learn DoA, with the direction term
    evaluated **only on active frames** (``I_active``) and averaged over those
    frames alone -- so the localization gradient no longer shrinks as the
    utterance gets sparser.

    Args:
        max_src (int): number of speaker slots; PIT is over all permutations.
        alpha (float): weight of the activity / magnitude term.
        beta (float): weight of the localization / direction term.
        deg (bool): True when azimuth/elevation labels are in DEGREES
                    (``DatasetRIR`` emits degrees). See ``ACCDOA_label``.
        active_thr (float): a target frame counts as active when
                    ``||P|| > active_thr``. VAD labels are 0/1 so 0.5 splits
                    them; lower it for soft VAD.
        eps (float): floor on the norm used for the unit-vector division
                    (``P / max(||P||, eps)``, as in ``F.normalize``). It also
                    bounds the direction gradient by ~1/eps -- with a true
                    1e-8 guard an all-but-zero estimate produces gradients of
                    order 1e5 early in training, so keep this loose (1e-3).

    ``forward`` has the same signature and returns the same scalar as
    ``PIT_ACCDOALoss``, so it is a drop-in replacement. The two terms of the
    winning permutation are kept in ``last_loss_norm`` / ``last_loss_dir``
    (detached, for logging).
    """

    def __init__(self, max_src, alpha=1.0, beta=1.0, deg=False, active_thr=0.5, eps=1e-3):
        super(PIT_SplitACCDOALoss, self).__init__()
        self.max_src = max_src
        self.alpha = alpha
        self.beta = beta
        self.deg = deg
        self.active_thr = active_thr
        self.eps = eps
        self.perms = list(itertools.permutations(range(self.max_src)))

        # Terms of the selected permutation, for TensorBoard logging.
        self.last_loss_norm = 0.0
        self.last_loss_dir = 0.0

    def _terms(self, estim, target):
        """Per-sample (B,) activity and localization terms for one permutation.

        estim / target : (B, N, T, 3)
        """
        norm_estim = torch.linalg.vector_norm(estim, dim=-1)     # (B,N,T)
        norm_target = torch.linalg.vector_norm(target, dim=-1)   # (B,N,T)

        # --- activity : magnitude of the ACCDOA vector encodes speech presence
        loss_norm = ((norm_estim - norm_target) ** 2).mean(dim=[1, 2])   # (B,)

        # --- localization : unit vectors, active frames only
        # F.normalize divides by max(||.||, eps), which keeps the gradient of a
        # near-zero estimate bounded instead of blowing up like 1/||P_hat||.
        unit_estim = F.normalize(estim, dim=-1, eps=self.eps)
        unit_target = F.normalize(target, dim=-1, eps=self.eps)
        se_dir = ((unit_estim - unit_target) ** 2).mean(dim=-1)          # (B,N,T)

        active = (norm_target > self.active_thr).to(se_dir.dtype)        # I_active
        n_active = active.sum(dim=[1, 2])                                # (B,)
        loss_dir = (se_dir * active).sum(dim=[1, 2]) / n_active.clamp(min=1.0)

        # A sample with no active frame contributes no direction gradient.
        loss_dir = torch.where(n_active > 0, loss_dir, torch.zeros_like(loss_dir))
        return loss_norm, loss_dir

    def forward(self, estim, target_vad, target_azimuth, target_elevation):
        """
        Args:
            estim: (Batch, Num_Sources, Time, 3) - Predicted ACCDOA vectors
            target_vad: (Batch, Num_Sources, Time`) - Ground truth VAD. Time dimension may differ from estim, but should be interpolated
            target_azimuth: (Batch, Num_Sources) - Ground truth azimuth angles (radians, or degrees if self.deg)
            target_elevation: (Batch, Num_Sources) - Ground truth elevation angles (radians, or degrees if self.deg)
        Returns:
            loss: Scalar tensor representing the PIT split ACCDOA loss.
        """
        target_accdoa = ACCDOA_label(target_vad, target_azimuth, target_elevation, deg=self.deg)  # [B,N,T,3]

        # Interpolate estimated ACCDOA to match the time dimension of target_vad if necessary
        if estim.shape[2] != target_accdoa.shape[2]:
            target_time = target_accdoa.shape[2]
            target_3 = target_accdoa.shape[3]
            estim = F.interpolate(estim, size=(target_time, target_3), mode='bilinear', align_corners=False)

        norm_terms, dir_terms = [], []
        for perm in self.perms:
            loss_norm, loss_dir = self._terms(estim[:, perm, :, :], target_accdoa)
            norm_terms.append(loss_norm)
            dir_terms.append(loss_dir)

        norm_terms = torch.stack(norm_terms, dim=1)   # (B, P)
        dir_terms = torch.stack(dir_terms, dim=1)     # (B, P)

        # PIT on the combined objective : the permutation is chosen once, both
        # terms then come from that same permutation.
        b_losses = self.alpha * norm_terms + self.beta * dir_terms
        min_loss_per_sample, best_perm = torch.min(b_losses, dim=1)

        idx = best_perm.unsqueeze(1)
        self.last_loss_norm = norm_terms.gather(1, idx).mean().detach()
        self.last_loss_dir = dir_terms.gather(1, idx).mean().detach()

        return torch.mean(min_loss_per_sample)


from itertools import combinations
class PairwisePearsonCorrelationLoss(nn.Module):
    def __init__(self, N: int, eps: float = 1e-8, chunk_size: int = None, center: bool = True):
        """
        Loss function to penalize pairwise Pearson correlation between N sources.

        chunk_size: when set, the correlation is computed per chunk and
        averaged (with an extra end-aligned chunk covering any remainder).
        The global (chunk_size=None) form is normalised by the full-signal
        norms, so one high-energy artifact anywhere zeroes the correlation —
        v90 exploited this with a burst in the last samples of stream 2. With
        chunks, an artifact only decorrelates its own chunk, so the exploit
        stops paying.
        center: subtract the per-chunk mean before correlating (true Pearson).
        """
        super(PairwisePearsonCorrelationLoss, self).__init__()
        self.comb = list(combinations(range(N), 2))  # All unique pairs of sources
        self.eps = eps
        self.chunk_size = chunk_size
        self.center = center

    def _chunk(self, sig: torch.Tensor) -> torch.Tensor:
        # sig: [B, T] -> [B, n_chunks, chunk_size]
        B, T = sig.shape
        cs = self.chunk_size
        if cs is None or T <= cs:
            return sig.unsqueeze(1)
        n_full = T // cs
        chunks = sig[..., : n_full * cs].reshape(B, -1, cs)
        if T % cs != 0:
            # cover the remainder with one end-aligned chunk (no blind tail)
            chunks = torch.cat([chunks, sig[..., -cs:].unsqueeze(1)], dim=1)
        return chunks

    def forward(self, x: torch.Tensor, clean: torch.Tensor, n_spks: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): Estimated sources tensor of shape [B, N, T]
            clean (torch.Tensor): Clean sources tensor of shape [B, N, T]
            n_spks (torch.Tensor): Number of speakers tensor of shape [B]
        Returns:
            torch.Tensor: Scalar loss value
        """
        B, N, T = x.shape
        if N <= 1:
            # If there is only 1 source, correlation between different sources cannot be computed.
            return torch.tensor(0.0, device=x.device, dtype=x.dtype)

        # Create a mask for samples that have 2 or more speakers
        # Shape: [B]
        valid_mask = (n_spks >= 2).float()

        # If there are no valid samples with >= 2 speakers in the current batch, return 0.0
        if valid_mask.sum() == 0:
            return torch.tensor(0.0, device=x.device, dtype=x.dtype, requires_grad=True)

        def Pearson(estim,target):
            # Compute Pearson Correlation Coefficient per chunk: [B, K]
            if self.center:
                estim  = estim  - estim.mean(dim=-1, keepdim=True)
                target = target - target.mean(dim=-1, keepdim=True)
            numerator = torch.sum(estim * target, dim=-1)
            denominator = torch.sqrt(torch.sum(estim ** 2, dim=-1) * torch.sum(target ** 2, dim=-1) + 1e-8)
            correlation = numerator / denominator
            return correlation

        loss = 0.0
        pair_count = 0
        for i, j in self.comb:
            # Check if both channels are valid for the active speakers
            # Assuming active speakers occupy the first n_spks channels
            # If your active channels are defined differently, this mask logic can be adjusted.
            speaker_mask = ((n_spks > i) & (n_spks > j)).float()

            # Combine batch validity mask and active speaker mask
            combined_mask = valid_mask * speaker_mask

            corr = Pearson(self._chunk(x[:, i, :]), self._chunk(x[:, j, :]))  # [B, K]
            squared_corr = (corr ** 2).mean(dim=-1)  # average over chunks: [B]

            # Apply mask to penalize only valid speaker pairs within valid samples
            squared_corr = squared_corr * combined_mask

            # Average over the valid samples for this specific pair
            loss += torch.sum(squared_corr) / (combined_mask.sum() + self.eps)
            pair_count += 1

        if pair_count == 0:
            return torch.tensor(0.0, device=x.device, dtype=x.dtype, requires_grad=True)

        return loss / pair_count


class SplitFeatureDecorrLoss(nn.Module):
    """Decorrelation penalty on the speaker-split features (aux['x_sep']).

    Anti-collapse term for the AttractorSplit/SplitModule stage. The waveform
    Pearson penalty can be satisfied by per-slot dropout noise (slots are
    folded into the batch dim in the decoder, so their dropout masks are
    independent); x_sep, however, is produced from ONE shared encoder forward
    by the dropout-free SplitModule, so any difference between slots must come
    from the deterministic attractor conditioning. Penalising slot similarity
    here pressures the deterministic function itself.

    Per active slot pair (i, j): relu(|cos(f_i, f_j)| - margin)^2, where f is
    the mean-centred flattened (T, F, C) feature. A collapsed pair has
    cos = 1 -> penalty (1 - margin)^2; once cos drops below the margin the
    gradient vanishes, so genuinely shared mixture structure is not punished.
    """
    def __init__(self, N: int, margin: float = 0.5, eps: float = 1e-8):
        super().__init__()
        self.comb = list(combinations(range(N), 2))
        self.margin = margin
        self.eps = eps

    def forward(self, x_sep: torch.Tensor, n_spks: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x_sep (torch.Tensor): Slot features of shape [B, N, T, F, C]
            n_spks (torch.Tensor): Number of speakers of shape [B]
        Returns:
            torch.Tensor: Scalar loss value
        """
        B, N = x_sep.shape[0], x_sep.shape[1]
        if N <= 1 or len(self.comb) == 0:
            return torch.tensor(0.0, device=x_sep.device, dtype=x_sep.dtype)

        feats = x_sep.reshape(B, N, -1)
        feats = feats - feats.mean(dim=-1, keepdim=True)

        loss = 0.0
        pair_count = 0
        total_mask = 0.0
        for i, j in self.comb:
            # both slots of the pair must be active (first n_spks slots are)
            pair_mask = ((n_spks > i) & (n_spks > j)).float()          # [B]
            cos = torch.sum(feats[:, i] * feats[:, j], dim=-1) / (
                feats[:, i].norm(dim=-1) * feats[:, j].norm(dim=-1) + self.eps)
            pen = torch.relu(cos.abs() - self.margin) ** 2
            loss += torch.sum(pen * pair_mask) / (pair_mask.sum() + self.eps)
            total_mask += pair_mask.sum()
            pair_count += 1

        if total_mask == 0:
            return torch.tensor(0.0, device=x_sep.device, dtype=x_sep.dtype, requires_grad=True)
        return loss / pair_count

#  Loss for clean mixture MSE.
class CleanMixMSELoss(nn.Module):
    """    
    Loss for After encoder and before decoder, to make encoder as noise suppressor.
    estim : [B, M, T] - Sum of Estimated sources
    clean : [B, M, T] - Sum of Clean sources
    """
    def __init__(self, chunk_sizes, reduction=torch.mean, overlap=0.5, type_weight=None, norm_window=False, weight_mag=1.0, weight_cplx=1.0, alpha_mag=None, **kwargs):
        super(CleanMixMSELoss, self).__init__()
        self.criterion = MultiscaleSpectrogramLoss(chunk_sizes=chunk_sizes, reduction=reduction, overlap=overlap, type_weight=type_weight, norm_window=norm_window, weight_mag=weight_mag, weight_cplx=weight_cplx, alpha_mag=alpha_mag, **kwargs)

    def forward(self, estim, clean_mix):
        #  estim : [B, M, T] - Sum of Estimated sources
        # clean_mix : [B, 1, T] - Sum of Clean sources

        # B,M,T -> B*M,T
        estim = estim.view(estim.size(0)*estim.size(1), estim.size(2))
        clean_mix = clean_mix.view(clean_mix.size(0)*clean_mix.size(1), clean_mix.size(2))
        loss = self.criterion(estim, clean_mix)
        return loss


### Integrated Loss Module
####### SpatialNet recipe (Quan & Li, TASLP 2024; NBSS models/io/loss.py) #####
# Same formulas as torchmetrics (zero_mean=False, eps = machine eps of the dtype), which NBSS calls.

class NegSISDRLoss(nn.Module):
    """
    -SI-SDR [dB]. output, target : (..., L) -> (...) if reduction='none', else mean.
    NBSS neg_si_sdr + pit=True  ==  PITLoss(ListLoss(['NegSISDRLoss']), reduction='none')
    (per-sample permutation). Undefined for an all-zero target -> use NegSASDRLoss then.
    """
    def __init__(self, reduction : str = "mean"):
        super().__init__()
        assert reduction in ("mean", "none"), reduction
        self.reduction = reduction

    def forward(self, output, target):
        eps = torch.finfo(output.dtype).eps
        alpha = ((output * target).sum(-1, keepdim=True) + eps) / ((target ** 2).sum(-1, keepdim=True) + eps)
        target = alpha * target
        val = ((target ** 2).sum(-1) + eps) / (((target - output) ** 2).sum(-1) + eps)
        loss = -10 * torch.log10(val)
        return loss.mean() if self.reduction == "mean" else loss


class NegSASDRLoss(nn.Module):
    """
    -SA-SDR [dB] (Neumann et al. 2022), aggregated over sources :
        SA-SDR = 10 log10( (sum_n ||s_n||^2 + eps) / (sum_n ||s_n - s_hat_n||^2 + eps) )   (eps per source, as torchmetrics)
    output, target : (B, N, L) or (B, L) (= N 1). An empty (all-zero) target stream is fine as long as
    one stream is active -- the reason SpatialNet uses it on LibriCSS.
    pit=True : permutation chosen per sample (NBSS pit(..., mode='permutation-wise')) -> do not wrap
    with PITLoss (loss.PITLoss.use : False).
    """
    def __init__(self, pit : bool = True, scale_invariant : bool = False, reduction : str = "mean"):
        super().__init__()
        assert reduction in ("mean", "none"), reduction
        self.pit = pit
        self.scale_invariant = scale_invariant
        self.reduction = reduction

    def _sa_sdr(self, output, target):
        eps = torch.finfo(output.dtype).eps
        if self.scale_invariant:
            alpha = ((output * target).sum(-1, keepdim=True) + eps) / ((target ** 2).sum(-1, keepdim=True) + eps)
            target = alpha * target
        num = ((target ** 2).sum(-1) + eps).sum(-1)
        den = (((target - output) ** 2).sum(-1) + eps).sum(-1)
        return 10 * torch.log10(num / den)

    def forward(self, output, target):
        if output.dim() == 2:
            output, target = output.unsqueeze(1), target.unsqueeze(1)
        N = output.shape[1]
        if self.pit and N > 1:
            val = torch.stack([self._sa_sdr(output[:, list(p)], target)
                               for p in itertools.permutations(range(N))], dim=1).max(dim=1).values
        else:
            val = self._sa_sdr(output, target)
        loss = -val
        return loss.mean() if self.reduction == "mean" else loss


class WhisperFeatLoss(nn.Module):
    """ASR-oriented loss : distance between estimate and target as a frozen Whisper encoder sees them.

        loss = weight_mel  * mean |M(y) - M(s)|
             + weight_feat * mean_l ( sum |h_l(y) - h_l(s)| / sum |h_l(s)| )

    M   : Whisper's log-mel front-end (80 / 128 mel, 25 ms window, 10 ms hop, floor = own max - 8, (. + 4) / 4)
    h_l : output of encoder block l (``layers`` : list of block indices, None = all ; the last block after ``ln_post``)

    The signals are zero-padded to ``pad_sec`` as the recogniser does (30 s : the encoder gets the input it gets
    when it transcribes the file) and only the frames / tokens (20 ms) that cover the signal are compared.
    Longer signals are cut into ``pad_sec`` pieces. Whisper is frozen and stays in eval mode ; the gradient
    reaches the estimate only.

    estim, target : (..., T) at 16 kHz
    """
    def __init__(self, model="base", weight_mel=1.0, weight_feat=1.0, layers=None, pad_sec=30.0, download_root=None):
        super().__init__()
        import whisper
        from whisper.audio import N_FFT, HOP_LENGTH, mel_filters
        w = whisper.load_model(model, device="cpu", download_root=download_root)
        self.encoder = w.encoder.float().eval().requires_grad_(False)
        self.n_fft, self.hop = N_FFT, HOP_LENGTH
        self.register_buffer("mel_fb", mel_filters("cpu", w.dims.n_mels).clone(), persistent=False)
        self.register_buffer("window", torch.hann_window(N_FFT), persistent=False)
        n_layer = len(self.encoder.blocks)
        self.layers = sorted(range(n_layer) if layers is None else [l % n_layer for l in layers])
        self.n_layer = n_layer
        self.weight_mel, self.weight_feat = weight_mel, weight_feat
        self.n_pad = int(round(pad_sec * 16000 / (2 * HOP_LENGTH))) * 2 * HOP_LENGTH   # whole encoder tokens
        assert self.n_pad // (2 * HOP_LENGTH) <= self.encoder.positional_embedding.shape[0]

    def train(self, mode=True):       # the encoder never leaves eval mode
        return super().train(False)

    def logmel(self, x):
        # x : B, n_pad -> B, n_mels, n_pad / hop
        X = torch.stft(x, self.n_fft, self.hop, window=self.window, return_complex=True)
        mag = X[..., :-1].abs().square()
        m = torch.clamp(self.mel_fb @ mag, min=1e-10).log10()
        m = torch.maximum(m, m.amax(dim=(1, 2), keepdim=True) - 8.0)
        return (m + 4.0) / 4.0

    def encode(self, mel):
        enc = self.encoder
        x = F.gelu(enc.conv1(mel))
        x = F.gelu(enc.conv2(x)).permute(0, 2, 1)
        x = x + enc.positional_embedding[: x.shape[1]]
        feats = []
        for i, block in enumerate(enc.blocks[: self.layers[-1] + 1]):
            x = block(x)
            if i in self.layers:
                feats.append(enc.ln_post(x) if i == self.n_layer - 1 else x)
        return feats

    def forward(self, estim, target):
        T = estim.shape[-1]
        y, s = estim.reshape(-1, T).float(), target.reshape(-1, T).float()
        n_seg = -(-T // self.n_pad)
        pad = n_seg * self.n_pad - T
        y = F.pad(y, (0, pad)).reshape(-1, self.n_pad)                # B * n_seg, n_pad
        s = F.pad(s, (0, pad)).reshape(-1, self.n_pad)
        n_valid = torch.full((n_seg,), self.n_pad, device=y.device)
        n_valid[-1] = self.n_pad - pad
        n_valid = n_valid.repeat(y.shape[0] // n_seg)                 # samples of signal in each segment
        n_frame = -(-n_valid // self.hop)
        n_token = -(-n_frame // 2)

        M_y = self.logmel(y)
        with torch.no_grad():
            M_s = self.logmel(s)
        mask = (torch.arange(M_y.shape[-1], device=y.device)[None] < n_frame[:, None])[:, None]     # B', 1, frames
        loss = self.weight_mel * ((M_y - M_s).abs() * mask).sum() / (mask.sum() * M_y.shape[1])

        if self.weight_feat > 0:
            with torch.no_grad():
                h_s = self.encode(M_s)
            h_y = self.encode(M_y)
            mask = (torch.arange(h_y[0].shape[1], device=y.device)[None] < n_token[:, None])[..., None]   # B', tokens, 1
            feat = 0.0
            for a, b in zip(h_y, h_s):
                feat = feat + ((a - b).abs() * mask).sum() / ((b.abs() * mask).sum() + EPS)
            loss = loss + self.weight_feat * feat / len(h_y)
        return loss


class AsymLogMelLoss(nn.Module):
    """Level-free, frame-equal log-mel distance that charges removed speech more than residual noise.

        y' = g y ,  g = <s, y> / <y, y>  per clip          (the output level is free, as in the cos-SDR term)
        L  = log10( mel |STFT|^2 + floor ) ,  floor = max_clip(mel of s) * 10^(-floor_db / 10)
        d  = L_s - L_y'                                     (> 0 : speech removed, < 0 : residual left) [bel]
        loss = mean over (active frames, active bands) of ( alpha * relu(d) + (1 - alpha) * relu(-d) ) ** power

    active frame : clean frame energy > clip max - frame_range_db   (pauses are not scored)
    active band  : clean band level   > clip max - band_range_db
    Every active frame counts the same whatever its level : a weak consonant attenuated by 10 dB costs what a vowel
    attenuated by 10 dB costs (energy-weighted and compressed-magnitude losses weight it by its level ; a per-chunk
    cos-SDR does not see a per-chunk gain at all). STFT 400 / 160 = the recogniser's frame.

    estim, target : (..., T) at ``sr``
    """
    def __init__(self, alpha=0.9, power=2.0, n_fft=400, n_hop=160, n_mels=80, sr=16000,
                 floor_db=80.0, frame_range_db=45.0, band_range_db=40.0, **kwargs):
        super().__init__()
        self.alpha, self.power = alpha, power
        self.n_fft, self.n_hop = n_fft, n_hop
        self.floor = 10.0 ** (-floor_db / 10.0)
        self.frame_thr = 10.0 ** (-frame_range_db / 10.0)
        self.band_thr = 10.0 ** (-band_range_db / 10.0)
        mel_fb = torch.from_numpy(librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels)).float()
        self.register_buffer("mel_fb", mel_fb, persistent=False)
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)

    def mel(self, x):
        X = torch.stft(x, self.n_fft, self.n_hop, window=self.window, return_complex=True)
        return self.mel_fb @ X.abs().square()                                    # B, n_mels, frames

    def forward(self, estim, target):
        T = estim.shape[-1]
        y, s = estim.reshape(-1, T).float(), target.reshape(-1, T).float()
        g = (s * y).sum(-1, keepdim=True) / ((y * y).sum(-1, keepdim=True) + EPS)
        M_y = self.mel(g * y)
        with torch.no_grad():
            M_s = self.mel(s)
            peak = M_s.amax(dim=(1, 2), keepdim=True)
            e = M_s.sum(1, keepdim=True)                                         # B, 1, frames
            mask = (e > e.amax(dim=2, keepdim=True) * self.frame_thr) & (M_s > peak * self.band_thr) & (peak > EPS)
            floor = peak * self.floor + EPS
            L_s = torch.log10(M_s + floor)
        d = L_s - torch.log10(M_y + floor)
        dist = (self.alpha * F.relu(d) + (1.0 - self.alpha) * F.relu(-d)) ** self.power
        return (dist * mask).sum() / mask.sum().clamp_min(1)


class SNRAwareSpecLoss(nn.Module):
    """Compressed-magnitude distance whose asymmetry follows the input SNR of the TF bin.

        y' = g y ,  g = <s, y> / <y, y>  per clip  if level_free (the output level is not scored) ,  else  y' = y
        q  = |S|^2 / |X - S|^2                                   input SNR of the bin ; X : mixture at the reference microphone
        d  = |S|^gamma - |Y'|^gamma                              (> 0 : speech removed, < 0 : residual left)
        alpha = alpha_speech where q >= snr_db , alpha_noise elsewhere
        loss  = sum( alpha * relu(d)^2 + (1 - alpha) * relu(-d)^2 ) / sum( |S|^(2 gamma) )      level_free
                                                                    / sum( |X|^(2 gamma) )      else (defined without a target too)

    Needs the mixture : called as loss(estim, target, mix=...) -- `ListLoss` passes it to terms with `needs_mix`.
    Clips without a target (s = 0) contribute nothing if level_free ; else their output is charged as residual, relative to the mixture.
    `parts()` returns the four sums (removed / residual x speech / noise bins) and the phase term.
    level_free = True with a level-free main loss (CosSDR) lets the output level run away (lv1_v154 : + 10 dB in two epochs) -> use False.

    w_phase > 0 adds the phase part of the compressed complex distance ||S|^gamma e^(j th_s) - |Y|^gamma e^(j th_y)|^2 = d^2 + 2 |S|^gamma |Y|^gamma (1 - cos(th_s - th_y)),
    in the speech bins only and with |Y|^gamma detached :
        loss += w_phase * sum_speech( 2 |S|^gamma sg(|Y'|^gamma) (1 - cos(th_s - th_y)) ) / norm
    The detach makes it a pure phase request : it cannot be lowered by removing magnitude (a complex / SDR distance can : optimum |Y| = |S| cos).
    """
    needs_mix = True

    def __init__(self, alpha_speech=0.9, alpha_noise=0.5, snr_db=-10.0, gamma=0.3, n_fft=512, n_hop=128, level_free=True, w_phase=0.0, **kwargs):
        super().__init__()
        self.level_free, self.w_phase = level_free, w_phase
        self.alpha_speech, self.alpha_noise = alpha_speech, alpha_noise
        self.snr = 10.0 ** (snr_db / 10.0)
        self.gamma, self.n_fft, self.n_hop = gamma, n_fft, n_hop
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)

    def stft(self, x):
        return torch.stft(x, self.n_fft, self.n_hop, window=self.window, return_complex=True)

    def parts(self, estim, target, mix):
        T = estim.shape[-1]
        y, s, x = estim.reshape(-1, T).float(), target.reshape(-1, T).float(), mix.reshape(-1, T).float()
        if self.level_free:
            y = y * ((s * y).sum(-1, keepdim=True) / ((y * y).sum(-1, keepdim=True) + EPS))
        Y_c = self.stft(y)
        P_y = Y_c.abs().square() + 1e-8
        Y = P_y ** (self.gamma / 2)
        with torch.no_grad():
            S_c = self.stft(s)
            X = self.stft(x)
            P_s, P_n = S_c.abs().square(), (X - S_c).abs().square()
            speech = P_s >= P_n * self.snr
            S = (P_s + 1e-8) ** (self.gamma / 2)
            norm = (S.square().sum() if self.level_free else ((X.abs().square() + 1e-8) ** self.gamma).sum()) + EPS
        under, over = F.relu(S - Y).square(), F.relu(Y - S).square()
        phase = estim.new_zeros(())
        if self.w_phase > 0:
            cos = (Y_c.real * S_c.real + Y_c.imag * S_c.imag) / (P_y.sqrt() * (P_s + 1e-8).sqrt())
            phase = (2.0 * S * Y.detach() * (1.0 - cos) * speech).sum() / norm
        return ((under * speech).sum() / norm, (over * speech).sum() / norm,
                (under * ~speech).sum() / norm, (over * ~speech).sum() / norm, phase)

    def forward(self, estim, target, mix=None):
        if mix is None:
            raise ValueError("SNRAwareSpecLoss needs the mixture : loss(estim, target, mix=noisy[:, ref_mic])")
        u_s, o_s, u_n, o_n, phase = self.parts(estim, target, mix)
        return (self.alpha_speech * u_s + (1.0 - self.alpha_speech) * o_s
                + self.alpha_noise * u_n + (1.0 - self.alpha_noise) * o_n + self.w_phase * phase)


class ListLoss(nn.Module):
    def __init__(self,hp, loss_list : list, weight_list = None):
        super(ListLoss, self).__init__()
        self.loss_list = loss_list
        self.hp = hp

        losses = []
        
        for loss in loss_list:
            cls = globals()[loss]
            m = cls(**hp[loss])
            self.add_module(loss,m)
            losses.append(m)

        self.weight = torch.ones(len(losses))

        if weight_list is not None:
            if len(weight_list) != len(losses):
                raise ValueError("weight_list must be the same length as loss_list")

            for i, weight in enumerate(weight_list):
                if weight is not None:
                    self.weight[i] = weight 

        self.n_modules = len(losses)
        self.losses = nn.ModuleList(losses)
        # terms that also read the mixture (reference microphone) : forward(output, target, mix=...)
        self.needs_mix = any(getattr(m, "needs_mix", False) for m in losses)
        
    def forward(self, output, target,return_dict=False, mix=None):
        self.weight = self.weight.to(output.device)
        loss = 0
        lost_dict = {}
        for i in range(self.n_modules):
            if getattr(self.losses[i], "needs_mix", False):
                l = self.losses[i](output, target, mix=mix) * self.weight[i]
            else:
                l = self.losses[i](output, target) * self.weight[i]
            loss += l
            if torch.isnan(l).any():   # .any() : losses with reduction='none' return (B,)
                print(f"Loss {self.loss_list[i]} is NaN")
            lost_dict[self.loss_list[i]] = l

        if return_dict:
            return loss, lost_dict
        return loss