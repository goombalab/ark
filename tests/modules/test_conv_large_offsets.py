"""Regression coverage for convolution pointers beyond signed 32-bit element offsets."""
import pytest
import torch
from fla.modules.convolution import causal_conv1d

@pytest.mark.parametrize('shape', [(64,65536,1024),(64,16384,2560),(64,32768,2560),(256,4096,2560),(512,4096,2560)])
@pytest.mark.parametrize('varlen', [False, True])
def test_conv_large_offsets(shape, varlen):
    if not torch.cuda.is_available():
        pytest.skip('CUDA required')
    b,t,d=shape
    if torch.cuda.mem_get_info()[0] < b*t*d*4 + 4*2**30:
        pytest.skip('Insufficient free memory for large-offset regression')
    if varlen and b*t//64 > 65535:
        pytest.skip('Existing packed convolution grid.y limit (65535 blocks)')
    x=torch.ones((b,t,d),device='cuda',dtype=torch.bfloat16)
    w=torch.arange(1,5,device='cuda',dtype=torch.bfloat16).expand(d,4).contiguous()
    cu=torch.arange(b+1,device='cuda',dtype=torch.int32)*t if varlen else None
    y,state=causal_conv1d(x=x.reshape(1,b*t,d) if varlen else x,weight=w,output_final_state=True,cu_seqlens=cu)
    y=y.reshape(b,t,d)
    start=torch.tensor([4,7,9,10],device='cuda',dtype=y.dtype)
    for i in range(b):
        torch.testing.assert_close(y[i,:4],start[:,None].expand(4,d),rtol=0,atol=0)
        assert bool((y[i,4:]==10).all())
    torch.testing.assert_close(state,torch.ones_like(state),rtol=0,atol=0)
