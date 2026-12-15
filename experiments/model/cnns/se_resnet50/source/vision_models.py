"""Architecture-complete vision networks for inference graph studies."""
from __future__ import annotations
import mindspore as ms
from mindspore import nn, ops

def conv(in_c,out_c,k,stride=1,pad=0,group=1):
    return nn.Conv2d(in_c,out_c,k,stride=stride,pad_mode="pad",padding=pad,group=group,has_bias=False)

class Bottleneck(nn.Cell):
    expansion=4
    def __init__(self,in_c,planes,stride=1,attention=None):
        super().__init__(); out_c=planes*4
        self.c1=conv(in_c,planes,1); self.b1=nn.BatchNorm2d(planes); self.c2=conv(planes,planes,3,stride,1); self.b2=nn.BatchNorm2d(planes); self.c3=conv(planes,out_c,1); self.b3=nn.BatchNorm2d(out_c); self.relu=nn.ReLU(); self.attention=attention(out_c) if attention else None
        self.down=nn.SequentialCell(conv(in_c,out_c,1,stride),nn.BatchNorm2d(out_c)) if stride!=1 or in_c!=out_c else None
    def construct(self,x):
        identity=x; y=self.relu(self.b1(self.c1(x))); y=self.relu(self.b2(self.c2(y))); y=self.b3(self.c3(y)); y=self.attention(y) if self.attention else y; identity=self.down(identity) if self.down else identity; return self.relu(y+identity)

class SE(nn.Cell):
    def __init__(self,c,reduction=16):
        super().__init__(); mid=max(8,c//reduction); self.fc1=nn.Dense(c,mid); self.fc2=nn.Dense(mid,c); self.relu=nn.ReLU(); self.sigmoid=nn.Sigmoid()
    def construct(self,x):
        y=ops.mean(x,axis=(2,3)); y=self.sigmoid(self.fc2(self.relu(self.fc1(y)))); return x*ops.reshape(y,(y.shape[0],y.shape[1],1,1))

class CBAM(nn.Cell):
    def __init__(self,c,reduction=16):
        super().__init__(); mid=max(8,c//reduction); self.m1=nn.Dense(c,mid); self.m2=nn.Dense(mid,c); self.relu=nn.ReLU(); self.sigmoid=nn.Sigmoid(); self.spatial=nn.Conv2d(2,1,7,pad_mode="pad",padding=3,has_bias=False)
    def mlp(self,x): return self.m2(self.relu(self.m1(x)))
    def construct(self,x):
        avg=ops.mean(x,axis=(2,3)); mx=ops.amax(x,axis=(2,3)); ch=self.sigmoid(self.mlp(avg)+self.mlp(mx)); x=x*ops.reshape(ch,(ch.shape[0],ch.shape[1],1,1)); avg=ops.mean(x,axis=1,keep_dims=True); mx=ops.amax(x,axis=1,keepdims=True); return x*self.sigmoid(self.spatial(ops.cat((avg,mx),axis=1)))

class AttentionResNet50(nn.Cell):
    def __init__(self,num_classes=1000,attention=None):
        super().__init__(); self.stem=nn.SequentialCell(conv(3,64,7,2,3),nn.BatchNorm2d(64),nn.ReLU(),nn.MaxPool2d(3,2,pad_mode="same")); self.in_c=64
        self.s1=self.layer(64,3,1,attention); self.s2=self.layer(128,4,2,attention); self.s3=self.layer(256,6,2,attention); self.s4=self.layer(512,3,2,attention); self.fc=nn.Dense(2048,num_classes)
    def layer(self,p,n,stride,a):
        cells=[Bottleneck(self.in_c,p,stride,a)]; self.in_c=p*4
        cells += [Bottleneck(self.in_c,p,1,a) for _ in range(n-1)]; return nn.SequentialCell(cells)
    def construct(self,x):
        x=self.s4(self.s3(self.s2(self.s1(self.stem(x))))); return self.fc(ops.mean(x,axis=(2,3)))

def se_resnet50(num_classes=1000): return AttentionResNet50(num_classes,SE)
def cbam_resnet50(num_classes=1000): return AttentionResNet50(num_classes,CBAM)

class ReLUConvBN(nn.Cell):
    def __init__(self,c1,c2,k,stride,pad): super().__init__(); self.net=nn.SequentialCell(nn.ReLU(),conv(c1,c2,k,stride,pad),nn.BatchNorm2d(c2))
    def construct(self,x): return self.net(x)
class SepConv(nn.Cell):
    def __init__(self,c,k,stride,pad): super().__init__(); self.net=nn.SequentialCell(nn.ReLU(),conv(c,c,k,stride,pad,c),conv(c,c,1),nn.BatchNorm2d(c),nn.ReLU(),conv(c,c,k,1,pad,c),conv(c,c,1),nn.BatchNorm2d(c))
    def construct(self,x): return self.net(x)
class DilConv(nn.Cell):
    def __init__(self,c,k,stride,pad,dilation=2): super().__init__(); self.relu=nn.ReLU(); self.dw=nn.Conv2d(c,c,k,stride=stride,pad_mode="pad",padding=pad,dilation=dilation,group=c,has_bias=False); self.pw=conv(c,c,1); self.bn=nn.BatchNorm2d(c)
    def construct(self,x): return self.bn(self.pw(self.dw(self.relu(x))))
class FactorizedReduce(nn.Cell):
    def __init__(self,c1,c2): super().__init__(); self.relu=nn.ReLU(); self.c1=conv(c1,c2//2,1,2); self.c2=conv(c1,c2//2,1,2); self.bn=nn.BatchNorm2d(c2)
    def construct(self,x):
        x=self.relu(x); return self.bn(ops.cat((self.c1(x),self.c2(x[:,:,1:,1:])),axis=1))
class Identity(nn.Cell):
    def construct(self,x): return x
def darts_op(name,c,stride):
    if name=="skip_connect": return Identity() if stride==1 else FactorizedReduce(c,c)
    if name=="max_pool_3x3": return nn.MaxPool2d(3,stride,pad_mode="same")
    if name=="avg_pool_3x3": return nn.AvgPool2d(3,stride,pad_mode="same")
    if name=="sep_conv_3x3": return SepConv(c,3,stride,1)
    if name=="sep_conv_5x5": return SepConv(c,5,stride,2)
    if name=="dil_conv_3x3": return DilConv(c,3,stride,2)
    return DilConv(c,5,stride,4)
NORMAL=(("sep_conv_3x3",1),("sep_conv_3x3",0),("skip_connect",0),("sep_conv_3x3",1),("skip_connect",0),("dil_conv_3x3",2),("sep_conv_3x3",0),("dil_conv_5x5",2))
REDUCE=(("max_pool_3x3",0),("max_pool_3x3",1),("skip_connect",2),("max_pool_3x3",1),("max_pool_3x3",0),("skip_connect",2),("skip_connect",2),("avg_pool_3x3",0))
class DARTSCell(nn.Cell):
    def __init__(self,genotype,c_prev_prev,c_prev,c,reduction,reduction_prev):
        super().__init__(); self.p0=FactorizedReduce(c_prev_prev,c) if reduction_prev else ReLUConvBN(c_prev_prev,c,1,1,0); self.p1=ReLUConvBN(c_prev,c,1,1,0); self.indices=[i for _,i in genotype]; self.ops=nn.CellList([darts_op(n,c,2 if reduction and i<2 else 1) for n,i in genotype])
    def construct(self,s0,s1):
        states=[self.p0(s0),self.p1(s1)]
        for i in range(4): states.append(self.ops[2*i](states[self.indices[2*i]])+self.ops[2*i+1](states[self.indices[2*i+1]]))
        return ops.cat((states[2],states[3],states[4],states[5]),axis=1)
class DARTSCifar10(nn.Cell):
    def __init__(self,c=36,layers=20,num_classes=10):
        super().__init__(); self.stem=nn.SequentialCell(conv(3,3*c,3,1,1),nn.BatchNorm2d(3*c)); cpp=cp=3*c; reduction_prev=False; cells=[]
        for i in range(layers):
            reduction=i in (layers//3,2*layers//3); c=c*2 if reduction else c; cell=DARTSCell(REDUCE if reduction else NORMAL,cpp,cp,c,reduction,reduction_prev); cells.append(cell); reduction_prev=reduction; cpp,cp=cp,4*c
        self.cell_list=nn.CellList(cells); self.fc=nn.Dense(cp,num_classes)
    def construct(self,x):
        s0=s1=self.stem(x)
        for cell in self.cell_list: s0,s1=s1,cell(s0,s1)
        return self.fc(ops.mean(s1,axis=(2,3)))

class NASNetNormalCell(nn.Cell):
    """NASNet-A normal cell with two predecessor states and five pairs."""
    def __init__(self, c_prev_prev, c_prev, c, reduction_prev):
        super().__init__()
        self.p0 = FactorizedReduce(c_prev_prev, c) if reduction_prev else ReLUConvBN(c_prev_prev, c, 1, 1, 0)
        self.p1 = ReLUConvBN(c_prev, c, 1, 1, 0)
        self.sep5_1 = SepConv(c, 5, 1, 2)
        self.sep3_1 = SepConv(c, 3, 1, 1)
        self.sep5_2 = SepConv(c, 5, 1, 2)
        self.sep3_2 = SepConv(c, 3, 1, 1)
        self.sep3_3 = SepConv(c, 3, 1, 1)
        self.avg1 = nn.AvgPool2d(3, 1, pad_mode="same")
        self.avg2 = nn.AvgPool2d(3, 1, pad_mode="same")
        self.avg3 = nn.AvgPool2d(3, 1, pad_mode="same")

    def construct(self, s0, s1):
        h0, h1 = self.p0(s0), self.p1(s1)
        x1 = self.sep5_1(h1) + self.sep3_1(h0)
        x2 = self.sep5_2(h0) + self.sep3_2(h0)
        x3 = self.avg1(h1) + h0
        x4 = self.avg2(h0) + self.avg3(h0)
        x5 = self.sep3_3(h1) + h1
        return ops.cat((x1, x2, x3, x4, x5), axis=1)


class NASNetReductionCell(nn.Cell):
    """NASNet-A reduction cell; all pair outputs have half resolution."""
    def __init__(self, c_prev_prev, c_prev, c, reduction_prev):
        super().__init__()
        self.p0 = FactorizedReduce(c_prev_prev, c) if reduction_prev else ReLUConvBN(c_prev_prev, c, 1, 1, 0)
        self.p1 = ReLUConvBN(c_prev, c, 1, 1, 0)
        self.sep5_1 = SepConv(c, 5, 2, 2)
        self.sep7_1 = SepConv(c, 7, 2, 3)
        self.sep7_2 = SepConv(c, 7, 2, 3)
        self.sep5_2 = SepConv(c, 5, 2, 2)
        self.sep3_1 = SepConv(c, 3, 2, 1)
        self.max1 = nn.MaxPool2d(3, 2, pad_mode="same")
        self.max2 = nn.MaxPool2d(3, 2, pad_mode="same")
        self.max3 = nn.MaxPool2d(3, 2, pad_mode="same")
        self.avg = nn.AvgPool2d(3, 2, pad_mode="same")

    def construct(self, s0, s1):
        h0, h1 = self.p0(s0), self.p1(s1)
        x1 = self.sep5_1(h1) + self.sep7_1(h0)
        x2 = self.max1(h1) + self.sep7_2(h0)
        x3 = self.avg(h1) + self.sep5_2(h0)
        x4 = self.max2(h1) + self.sep3_1(h0)
        x5 = self.max3(h1) + self.max3(h0)
        return ops.cat((x1, x2, x3, x4, x5), axis=1)


class NASNetAMobile(nn.Cell):
    """Complete NASNet-A-Mobile topology with 4 normal cells per stage."""
    def __init__(self, filters=44, repeats=4, num_classes=1000):
        super().__init__()
        stem_channels = filters * 2
        self.stem = ReLUConvBN(3, stem_channels, 3, 2, 1)
        c_prev_prev = c_prev = stem_channels
        reduction_prev = False
        cells = []
        c = filters
        for stage in range(3):
            for _ in range(repeats):
                cell = NASNetNormalCell(c_prev_prev, c_prev, c, reduction_prev)
                cells.append(cell)
                reduction_prev = False
                c_prev_prev, c_prev = c_prev, 5 * c
            if stage < 2:
                c *= 2
                cell = NASNetReductionCell(c_prev_prev, c_prev, c, reduction_prev)
                cells.append(cell)
                reduction_prev = True
                c_prev_prev, c_prev = c_prev, 5 * c
        self.cell_list = nn.CellList(cells)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=0.5)
        self.fc = nn.Dense(c_prev, num_classes)

    def construct(self, x):
        s0 = s1 = self.stem(x)
        for cell in self.cell_list:
            s0, s1 = s1, cell(s0, s1)
        x = ops.mean(self.relu(s1), axis=(2, 3))
        return self.fc(self.dropout(x))
