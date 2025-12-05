import torch
import torch.nn as nn
from module.utils import MODEL_REGISTOR, MODEL_REGISTOR_MT, timer_wrap
from module.modules import *
from CMT.transformer import TransformerEncoder
from GraphAttentionLayer import GraphAttentionLayer

def get_model(model_name, input_shape, output_shape, *args, **kwargs):
    if model_name in MODEL_REGISTOR.registered_names():
        return MODEL_REGISTOR.get(model_name)(input_shape, output_shape, *args, **kwargs)
    else:
        raise NotImplementedError


def get_model_MT(model_name, *args, **kwargs):
    if model_name in MODEL_REGISTOR_MT.registered_names():
        return MODEL_REGISTOR_MT.get(model_name)(*args, **kwargs)
    else:
        raise NotImplementedError


class BaseModel(nn.Module):
    def __init__(self, input_shape=None, output_shape=None):
        super(BaseModel, self).__init__()
        self.input_shape = input_shape
        self.output_shape = output_shape

    def __build_pseudo_input(self, input_shape=None):
        if input_shape is None:
            input_shape = self.input_shape
        temp_x_ = torch.rand(input_shape)
        temp_x = temp_x_.unsqueeze(0)
        return temp_x

    def get_tensor_shape(self, forward_func, input_shape=None):
        pseudo_x = self.__build_pseudo_input(input_shape)
        pseudo_y = forward_func(pseudo_x)
        return pseudo_y.shape


@MODEL_REGISTOR.register()
class HDPAAF(BaseModel):
########### 没有pooling
    def __init__(self, dropoutRate: float = 0.5, kernLength_1: int = 15, num_class = 2):
        super().__init__()
        EEG_chan = 14
        PPS_chan = 1
        ###################
        EEG_F1 = EEG_chan * 2
        EEG_F2 = EEG_F1 * 2
        ##################
        PPS_F1 = PPS_chan * 2
        PPS_F2 = PPS_F1 * 2
        self.num_class = num_class

        downSample_1, downSample_2 = 4, 5
############# EEG #####################
        self.stage0_1 = nn.Sequential(
            nn.Conv2d(EEG_chan, EEG_F2, (1, kernLength_1), groups=EEG_chan),
        )
        self.stage1_1 = nn.Sequential(
            nn.Conv2d(EEG_F2, EEG_F2, (1, kernLength_1), groups=EEG_F2),
            nn.BatchNorm2d(EEG_F2),
            nn.ReLU(),
            nn.Dropout(dropoutRate)
        )

        self.stage2_1 = nn.Sequential(
            SeparableConv2d(EEG_F2, EEG_F2, kernel_size=kernLength_1, padding=kernLength_1 // 2),
            SeparableConv2d(EEG_F2, EEG_F2, kernel_size=kernLength_1, padding=kernLength_1 // 4),
            nn.BatchNorm2d(EEG_F2),
            nn.ReLU(),
            nn.Dropout(dropoutRate)
        )
        self.merge_s1_1 = nn.Sequential(
            nn.AvgPool2d((1, downSample_1)),
        )
############### PPS ##################

        self.stage0_ECG_1 = nn.Sequential(
            nn.Conv2d(PPS_chan, PPS_F2, (1, kernLength_1), groups=PPS_chan),
        )
        self.stage1_ECG_1 = nn.Sequential(
            nn.Conv2d(PPS_F2, PPS_F2, (1, kernLength_1), groups=PPS_F2),
            nn.BatchNorm2d(PPS_F2),
            nn.ReLU(),
            nn.Dropout(dropoutRate)
        )
        self.stage2_ECG_1 = nn.Sequential(
            SeparableConv2d(PPS_F2, PPS_F2, kernel_size=kernLength_1, padding=kernLength_1 // 2),
            SeparableConv2d(PPS_F2, PPS_F2, kernel_size=kernLength_1, padding=kernLength_1 // 4),
            nn.BatchNorm2d(PPS_F2),
            nn.ReLU(),
            nn.Dropout(dropoutRate)
        )
        self.merge_s1_ECG_1 = nn.Sequential(
            nn.AvgPool2d((1, downSample_1)),
        )

        self.EEG_CMT_crossK = TransformerEncoder(embed_dim=5,
                                         num_heads=5,  # 8
                                         layers=3,
                                         attn_dropout=0.1,
                                         relu_dropout=0.1,
                                         res_dropout=0.1,
                                         embed_dropout=0.1,
                                         attn_mask=False)
        self.PPS_CMT_crossK = TransformerEncoder(embed_dim=5,
                                         num_heads=5,  # 8
                                         layers=3,
                                         attn_dropout=0.1,
                                         relu_dropout=0.1,
                                         res_dropout=0.1,
                                         embed_dropout=0.1,
                                         attn_mask=False)

        self.EEG_CMT_crossV = TransformerEncoder(embed_dim=5,
                                                 num_heads=5,  # 8
                                                 layers=3,
                                                 attn_dropout=0.1,
                                                 relu_dropout=0.1,
                                                 res_dropout=0.1,
                                                 embed_dropout=0.1,
                                                 attn_mask=False)
        self.PPS_CMT_crossV = TransformerEncoder(embed_dim=5,
                                                 num_heads=5,  # 8
                                                 layers=3,
                                                 attn_dropout=0.1,
                                                 relu_dropout=0.1,
                                                 res_dropout=0.1,
                                                 embed_dropout=0.1,
                                                 attn_mask=False)

################################################################

        self.classifier = nn.Sequential(
            nn.Linear(310, self.num_class)
        )

        self.GAT_EEG_layer1 = GraphAttentionLayer(5, 5)
        self.GAT_PPS_layer1 = GraphAttentionLayer(5, 5)

        self.GAT_EEG_layer2 = GraphAttentionLayer(5, 5)
        self.GAT_PPS_layer2 = GraphAttentionLayer(5, 5)

        # self.GAT_EEG_layer3 = GraphAttentionLayer(5, 5)
        # self.GAT_PPS_layer3 = GraphAttentionLayer(5, 5)

        # self.GAT_EEG_layer4 = GraphAttentionLayer(5, 5)
        # self.GAT_PPS_layer4 = GraphAttentionLayer(5, 5)

        # self.GAT_EEG_layer5 = GraphAttentionLayer(5, 5)
        # self.GAT_PPS_layer5 = GraphAttentionLayer(5, 5)

    # @timer_wrap
    def forward(self, x: torch.Tensor):
        # print(x.shape)
        # (18, 60, 64, 16, 5)
        x = x.permute(0, 2, 3 ,1)
        # print(x.shape)
        eeg = x[:, 0:14, :, :]
        ecg = x[:, 14:15, :, :]
        # emg = x[:, 34:36, :]

        eeg_embed = self.forward_embed_EEG(eeg)
        ecg_embed = self.forward_embed_PPS(ecg)
        # print(eeg_embed.shape)
        # print(ecg_embed.shape)
        eeg_gat_1, ecg_gat_1 = self.forward_GDF_layer1(torch.squeeze(eeg_embed), torch.squeeze(ecg_embed))
        # eeg_gat_1, ecg_gat_1 = self.forward_GDF_layer1(torch.squeeze(eeg_embed, dim=-1), torch.squeeze(ecg_embed, dim=-1))
        eeg_gat_2, ecg_gat_2 = self.forward_GDF_layer2(eeg_gat_1, ecg_gat_1)
        # eeg_gat_3, ecg_gat_3 = self.forward_GDF_layer3(eeg_gat_2, ecg_gat_2)
        # eeg_gat_4, ecg_gat_4 = self.forward_GDF_layer4(eeg_gat_3, ecg_gat_3)
        # eeg_gat_5, ecg_gat_5 = self.forward_GDF_layer5(eeg_gat_4, ecg_gat_4)

        multilevel_eeg = torch.mean(torch.concat((torch.unsqueeze(torch.squeeze(eeg_embed), dim=1), torch.unsqueeze(eeg_gat_1, dim=1),
                                                  torch.unsqueeze(eeg_gat_2, dim=1)), dim=1), dim=1)

        multilevel_pps = torch.mean(torch.concat((torch.unsqueeze(torch.squeeze(ecg_embed), dim=1),torch.unsqueeze(ecg_gat_1, dim=1),
                                                  torch.unsqueeze(ecg_gat_2, dim=1)), dim=1), dim=1)

        # multilevel_eeg = torch.mean(
        #     torch.concat((torch.unsqueeze(torch.squeeze(eeg_embed, dim=-1), dim=1), torch.unsqueeze(eeg_gat_1, dim=1),
        #                   torch.unsqueeze(eeg_gat_2, dim=1)), dim=1), dim=1)
        #
        # multilevel_pps = torch.mean(
        #     torch.concat((torch.unsqueeze(torch.squeeze(ecg_embed, dim=-1), dim=1), torch.unsqueeze(ecg_gat_1, dim=1),
        #                   torch.unsqueeze(ecg_gat_2, dim=1)), dim=1), dim=1)
        # (bs, ch, fre) = (64, ch, 5)
        # (x_in_q, x_in_k, x_in_v)
        eeg_pool_embed = torch.unsqueeze(torch.mean(multilevel_eeg, dim=1), dim=1)
        pps_pool_embed = torch.unsqueeze(torch.mean(multilevel_pps, dim=1), dim=1)


        fused_MM = torch.unsqueeze(torch.mean(torch.cat((eeg_pool_embed, pps_pool_embed), dim=1), dim=1), dim=1)
        fused_MM_ = fused_MM.permute(1, 0, 2)


        multilevel_eeg_ = eeg_pool_embed.permute(1, 0, 2)
        multilevel_pps_ = pps_pool_embed.permute(1, 0, 2)


        eeg_crossK = self.EEG_CMT_crossK(fused_MM_, multilevel_pps_ , multilevel_eeg_)
        # eeg_crossK = optimized_eeg_crossK.permute(1, 0, 2)

        pps_crossK = self.PPS_CMT_crossK(fused_MM_, multilevel_eeg_, multilevel_pps_)
        # fused_pps = optimized_pps.permute(1, 0, 2)
        fused_MM_crossK = torch.unsqueeze(torch.mean(torch.cat((eeg_crossK, pps_crossK), dim=0), dim=0), dim=0)

###########################################################################################################

        eeg_crossV = self.EEG_CMT_crossV(fused_MM_crossK, eeg_crossK, pps_crossK)
        optimized_eeg = eeg_crossV.permute(1, 0, 2)

        pps_crossV = self.PPS_CMT_crossV(fused_MM_crossK, pps_crossK, eeg_crossK)
        optimized_pps = pps_crossV.permute(1, 0, 2)



        fusion_modality  = torch.cat((optimized_eeg,  optimized_pps), dim=1)

        out = torch.cat((multilevel_eeg, multilevel_pps, fusion_modality), dim=1)
        out = out.view(out.size()[0], -1)
        y2 = self.classifier(out)

        return y2
###############################################
    def forward_embed_EEG(self, x):

        # x = x.reshape
        x_brach_1 = self.stage0_1(x)
        for stage1_1 in self.stage1_1:
            x_brach_1 = stage1_1(x_brach_1)
        x_brach_1 = self.merge_s1_1(x_brach_1)
        for stage2_1 in self.stage2_1:
            x_brach_1 = stage2_1(x_brach_1)

        return x_brach_1

    def forward_embed_PPS(self, x):
        x_brach_1 = self.stage0_ECG_1(x)
        for stage1_ECG_1 in self.stage1_ECG_1:
            x_brach_1 = stage1_ECG_1(x_brach_1)
        x_brach_1 = self.merge_s1_ECG_1(x_brach_1)
        for stage2_ECG_1 in self.stage2_ECG_1:
            x_brach_1 = stage2_ECG_1(x_brach_1)

        # print(x.shape)
        return x_brach_1
##############################################
    def forward_GDF_layer1(self, eeg_embed, pps_embed):
        eeg_bn_ = self.GAT_EEG_layer1(eeg_embed)
        pps_bn_ = self.GAT_PPS_layer1(pps_embed)
        return eeg_bn_, pps_bn_

    def forward_GDF_layer2(self, eeg_embed, pps_embed):
        eeg_bn_ = self.GAT_EEG_layer2(eeg_embed)
        pps_bn_ = self.GAT_PPS_layer2(pps_embed)
        return eeg_bn_, pps_bn_

    # def forward_GDF_layer3(self, eeg_embed, pps_embed):
    #     eeg_bn_ = self.GAT_EEG_layer3(eeg_embed)
    #     pps_bn_ = self.GAT_PPS_layer3(pps_embed)
    #     return eeg_bn_, pps_bn_

    # def forward_GDF_layer4(self, eeg_embed, pps_embed):
    #     eeg_bn_ = self.GAT_EEG_layer4(eeg_embed)
    #     pps_bn_ = self.GAT_PPS_layer4(pps_embed)
    #     return eeg_bn_, pps_bn_

    # def forward_GDF_layer5(self, eeg_embed, pps_embed):
    #     eeg_bn_ = self.GAT_EEG_layer5(eeg_embed)
    #     pps_bn_ = self.GAT_PPS_layer5(pps_embed)
    #     return eeg_bn_, pps_bn_
