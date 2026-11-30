"""Exercise the native ACT/AdamW/EMA checkpoint and resumed update on CPU."""
import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

parser=argparse.ArgumentParser()
parser.add_argument('checkout')
parser.add_argument('output')
args=parser.parse_args()
root=Path(__file__).resolve().parent
checkout=Path(args.checkout).resolve()
sys.path.insert(0,str(checkout/'src'))

import torch
from safetensors.torch import load_file
from lerobot.common.train_utils import save_checkpoint,load_training_metadata
from lerobot.configs.default import DatasetConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.configs.types import FeatureType,PolicyFeature
from lerobot.optim.ema import EMA,ConstantEMAConfig,save_ema_state,load_ema_state
from lerobot.optim.optimizers import load_optimizer_state
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.utils.constants import ACTION,OBS_STATE,TRAINING_STATE_DIR,PRETRAINED_MODEL_DIR,PRETRAINED_MODEL_EMA_DIR,EMA_STATE

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.manual_seed(731)

def digest(tensors):
    h=hashlib.sha256()
    for name,tensor in sorted(tensors.items()):
        h.update(name.encode());h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def update(policy,optimizer,ema,batch):
    policy.train();optimizer.zero_grad(set_to_none=True)
    loss,_=policy(batch)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy.parameters(),10.)
    optimizer.step();ema.step(policy)
    return loss.item()

config=ACTConfig(device='cpu',push_to_hub=False,pretrained_backbone_weights=None,
    chunk_size=4,n_action_steps=4,dim_model=32,n_heads=4,dim_feedforward=64,
    n_encoder_layers=1,n_decoder_layers=1,use_vae=False,dropout=0.,
    input_features={OBS_STATE:PolicyFeature(FeatureType.STATE,(2,)),
        'observation.images.camera':PolicyFeature(FeatureType.VISUAL,(3,64,64))},
    output_features={ACTION:PolicyFeature(FeatureType.ACTION,(2,))})
policy=ACTPolicy(config).to(memory_format=torch.channels_last)
optimizer=config.get_optimizer_preset().build(policy.get_optim_params())
ema_config=ConstantEMAConfig(decay=.9);ema=EMA(policy,ema_config)
batch={OBS_STATE:torch.randn(2,2),'observation.images.camera':torch.rand(2,3,64,64),
    ACTION:torch.randn(2,4,2),'action_is_pad':torch.zeros(2,4,dtype=torch.bool)}
losses=[update(policy,optimizer,ema,batch) for _ in range(2)]
before=digest(policy.state_dict());before_ema=digest(ema.averages)
strides={name:tensor.stride() for name,tensor in policy.named_parameters()}
ema_strides={name:tensor.stride() for name,tensor in ema.averages.items()}
cfg=TrainPipelineConfig(dataset=DatasetConfig(repo_id='validation/generated-observations'),policy=config,
                       ema=ema_config,batch_size=2,steps=3)
cfg.parallelism.resolve(1)
result={'torch':torch.__version__,'source_root':str(checkout),'model':'native ACT/resnet18, generated observations; no pretrained weights',
    'layout':'channels_last','steps_before_checkpoint':2,'losses':losses,
    'parameter_count':sum(p.numel() for p in policy.parameters()),
    'noncontiguous_parameters':sum(not p.is_contiguous() for p in policy.parameters()),
    'noncontiguous_ema':sum(not t.is_contiguous() for t in ema.averages.values()),
    'source_sha256':{name:hashlib.sha256((checkout/name).read_bytes()).hexdigest() for name in [
        'src/lerobot/optim/ema.py','src/lerobot/optim/optimizers.py']}}
with tempfile.TemporaryDirectory(prefix='act-checkpoint-layout-',dir=root) as directory:
    checkpoint=Path(directory)/'000002'
    try:
        save_checkpoint(checkpoint,2,cfg,policy,optimizer,ema=ema)
        result['checkpoint']='success'
        result['files']=[str(p.relative_to(checkpoint)) for p in sorted(checkpoint.rglob('*')) if p.is_file()]
        result['metadata']=load_training_metadata(checkpoint/TRAINING_STATE_DIR)
        result['saved_live_weights_exact']=digest(load_file(checkpoint/PRETRAINED_MODEL_DIR/'model.safetensors'))==before
        saved_average=load_file(checkpoint/PRETRAINED_MODEL_EMA_DIR/'model.safetensors')
        result['saved_average_weights_exact']=all(torch.equal(saved_average[n],v) for n,v in ema.averages.items())
        resumed=ACTPolicy.from_pretrained(checkpoint/PRETRAINED_MODEL_DIR,local_files_only=True).to(memory_format=torch.channels_last)
        resumed_optimizer=config.get_optimizer_preset().build(resumed.get_optim_params())
        load_optimizer_state(resumed_optimizer,checkpoint/TRAINING_STATE_DIR)
        resumed_ema=EMA(resumed,ema_config);load_ema_state(resumed_ema,checkpoint/TRAINING_STATE_DIR)
        result['restored_ema_updates']=resumed_ema.num_updates
        result['restored_ema_exact']=digest(resumed_ema.averages)==before_ema
        result['live_weights_unchanged_by_save']=digest(policy.state_dict())==before
        result['live_ema_unchanged_by_save']=digest(ema.averages)==before_ema
        result['live_parameter_layouts_unchanged']=strides=={n:p.stride() for n,p in policy.named_parameters()}
        result['live_ema_layouts_unchanged']=ema_strides=={n:t.stride() for n,t in ema.averages.items()}
        next_live=update(policy,optimizer,ema,batch);next_resumed=update(resumed,resumed_optimizer,resumed_ema,batch)
        result['next_loss']={'uninterrupted':next_live,'resumed':next_resumed}
        result['next_parameter_max_abs']=max((a-b).abs().max().item() for a,b in zip(policy.parameters(),resumed.parameters(),strict=True))
        result['next_ema_max_abs']=max((v-resumed_ema.averages[n]).abs().max().item() for n,v in ema.averages.items())
        result['next_model_state_bitwise_equal']=digest(policy.state_dict())==digest(resumed.state_dict())
        result['next_ema_bitwise_equal']=digest(ema.averages)==digest(resumed_ema.averages)
        result['next_optimizer_bitwise_equal']=all(
            torch.equal(v,resumed_optimizer.state[rp][k])
            for p,rp in zip(policy.parameters(),resumed.parameters(),strict=True)
            for k,v in optimizer.state[p].items())
    except Exception as exc:
        result['checkpoint_error']={'type':type(exc).__name__,'message':str(exc)}
    if result.get('checkpoint')!='success':
        try:
            save_ema_state(ema,Path(directory))
            result['direct_ema_save']='success'
        except Exception as exc:
            result['direct_ema_error']={'type':type(exc).__name__,'message':str(exc)}
Path(args.output).write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
