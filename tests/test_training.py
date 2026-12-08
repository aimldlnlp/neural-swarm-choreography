import numpy as np
import torch

from hive.training import Policy, metrics, tiny_overfit


def test_model_counts_and_batch_prediction_parity():
    torch.set_num_threads(2)
    for inputs,count in ((26,6018),(6,4738)):
        torch.manual_seed(3)
        model=Policy(inputs).eval()
        assert sum(p.numel() for p in model.parameters())==count
        x=torch.randn(8,inputs)
        with torch.inference_mode():
            batched=model(x)
            separate=torch.cat([model(row[None]) for row in x])
        torch.testing.assert_close(batched,separate,rtol=1e-5,atol=1e-6)


def test_tiny_overfit_and_undefined_r2():
    torch.set_num_threads(2)
    initial,final=tiny_overfit()
    assert final < initial*.01
    result=metrics(np.zeros((3,2)),np.zeros((3,2)))
    assert result['rmse_m_per_s']==0 and result['r2_by_axis']==[None,None]
