import math


def _make_divisible(v, divisor=8, min_value=None):
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


def out_dim(x, k=3, s=1, p=1, d=1):
    # PyTorch Conv2d output size (floor)
    return math.floor((x + 2 * p - d * (k - 1) - 1) / s + 1)


def conv_macs(h, w, cin, cout, k=1, groups=1):
    # General grouped conv MACs:
    return h * w * (k * k) * (cin / groups) * cout


def dw_macs(h, w, c, k=3):
    return h * w * (k * k) * c


# --- NOVAS FUNÇÕES DE CONTAGEM DE PARÂMETROS ---
def count_conv_params(cin, cout, k=1, groups=1, bias=False):
    # Params = (K * K * Cin/Groups * Cout) + (Cout if bias else 0)
    params = (k * k) * (cin // groups) * cout
    if bias:
        params += cout
    return params


def count_bn_params(c):
    # Gamma + Beta
    return 2 * c


def count_linear_params(cin, cout, bias=True):
    # Weights + Bias
    params = cin * cout
    if bias:
        params += cout
    return params


# -----------------------------------------------


def mobilenetv2_stats(mode="baseline", width_mult=1.0, input_res=224, num_classes=4):
    if mode == "baseline":
        setting = [
            [1, 16, 1, 1],
            [6, 24, 2, 2],
            [6, 32, 3, 2],
            [6, 64, 4, 2],
            [6, 96, 3, 1],
            [6, 160, 3, 2],
            [6, 320, 1, 1],
        ]
        # Baseline classifier: apenas Linear
        classifier_fc = [(512, num_classes)]
    else:  # proposed
        setting = [
            [1, 16, 1, 1],
            [6, 24, 2, 2],
            [6, 32, 3, 2],
            [6, 64, 4, 2],
            [6, 96, 4, 2],
            [6, 160, 1, 1],
        ]
        # Proposed classifier: Linear -> BN -> Dropout -> Linear
        classifier_fc = [(1280, 64), (64, num_classes)]

    macs = 0.0
    params = 0.0
    h = w = input_res

    # ---------------------------------------------------------
    # 1. STEM: Conv3x3 s2
    # ---------------------------------------------------------
    input_channel = _make_divisible(32 * width_mult, 8)
    h = out_dim(h, k=3, s=2, p=1)
    w = out_dim(w, k=3, s=2, p=1)

    # MACs
    macs += conv_macs(h, w, 3, input_channel, k=3, groups=1)
    # Params (Conv + BN)
    params += count_conv_params(3, input_channel, k=3, bias=False)
    params += count_bn_params(input_channel)

    cin = input_channel

    # ---------------------------------------------------------
    # 2. INVERTED RESIDUAL BLOCKS
    # ---------------------------------------------------------
    for t, c, n, s in setting:
        cout = _make_divisible(c * width_mult, 8)
        for i in range(n):
            stride = s if i == 0 else 1
            hidden = int(round(cin * t))

            # --- Expansion 1x1 (se t != 1) ---
            if t != 1:
                macs += conv_macs(h, w, cin, hidden, k=1, groups=1)
                # Params (Conv + BN)
                params += count_conv_params(cin, hidden, k=1, bias=False)
                params += count_bn_params(hidden)

            # --- Depthwise 3x3 ---
            hout = out_dim(h, k=3, s=stride, p=1)
            wout = out_dim(w, k=3, s=stride, p=1)

            macs += dw_macs(hout, wout, hidden, k=3)
            # Params (Conv DW + BN)
            params += count_conv_params(hidden, hidden, k=3, groups=hidden, bias=False)
            params += count_bn_params(hidden)

            # --- Projection 1x1 ---
            macs += conv_macs(hout, wout, hidden, cout, k=1, groups=1)
            # Params (Conv + BN)
            params += count_conv_params(hidden, cout, k=1, bias=False)
            params += count_bn_params(cout)

            h, w = hout, wout
            cin = cout

    # ---------------------------------------------------------
    # 3. HEAD: Conv1x1 (cin -> 1280)
    # ---------------------------------------------------------
    last_channel = 1280
    macs += conv_macs(h, w, cin, last_channel, k=1, groups=1)
    # Params (Conv + BN)
    params += count_conv_params(cin, last_channel, k=1, bias=False)
    params += count_bn_params(last_channel)

    # ---------------------------------------------------------
    # 4. CLASSIFIER
    # ---------------------------------------------------------
    # Baseline: Dropout -> Linear
    # Proposed: Linear -> BN -> ReLU -> Dropout -> Linear

    if mode == "baseline":
        # Apenas a camada Linear final
        nin, nout = classifier_fc[0]
        macs += nin * nout
        params += count_linear_params(nin, nout, bias=True)

    else:  # proposed
        # Linear (1280 -> 64)
        macs += 1280 * 64
        params += count_linear_params(1280, 64, bias=True)

        # BatchNorm1d(64) - Específico do modelo proposto
        params += count_bn_params(64)

        # Linear (64 -> num_classes)
        macs += 64 * num_classes
        params += count_linear_params(64, num_classes, bias=True)

    return macs, params


def print_stats(mode, width_mult=1.0, input_res=224, num_classes=4, mul_add=False):
    macs, params = mobilenetv2_stats(mode, width_mult, input_res, num_classes)

    flops = (2.0 * macs) if mul_add else macs
    flops_str = "GFLOPs" if mul_add else "GMACs "

    print(
        f"Mode={mode:8s} | {flops_str} = {flops/1e9:.4f} | Params = {params/1e6:.4f} M"
    )


if __name__ == "__main__":
    # Ajuste num_classes para o seu problema (ex.: 4 classes)
    for mul_add in (False, True):
        print(
            f"\n=== Contagem como {'2*MACs (mul+add)' if mul_add else 'MACs (convenção comum de FLOPs)'} ==="
        )
        print_stats(
            "baseline", width_mult=1.0, input_res=224, num_classes=4, mul_add=mul_add
        )
        print_stats(
            "proposed", width_mult=1.0, input_res=224, num_classes=4, mul_add=mul_add
        )
