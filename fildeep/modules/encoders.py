import torch
import torch.nn as nn
import torchvision.models as models


class CharacteristicLineEncoder(nn.Module):
    """CLE: encode a 3D characteristic line into local and global tokens."""

    def __init__(self, dim=3, input_length=300, seq_length=60, emb_dim=64):
        super().__init__()
        self.dim = dim
        self.input_length = input_length
        self.seq_length = seq_length
        self.emb_dim = emb_dim
        points_per_region = input_length // seq_length

        self.local_emb_nn = nn.Conv1d(dim, emb_dim, 1)
        self.local_region_nn = nn.ModuleList(
            [nn.Conv1d(points_per_region, 1, 1) for _ in range(seq_length)]
        )
        self.global_emb_nn = nn.Conv1d(dim, emb_dim, 1)
        self.global_nn = nn.Conv1d(input_length, 1, 1)
        self.relu = nn.ReLU()

    def forward(self, characteristic_line):
        global_feature = self.relu(self.global_emb_nn(characteristic_line)).transpose(1, 2)
        global_feature = self.relu(self.global_nn(global_feature))

        local_feature = self.relu(self.local_emb_nn(characteristic_line)).transpose(1, 2)
        local_feature = list(torch.chunk(local_feature, self.seq_length, dim=1))
        for index, region_layer in enumerate(self.local_region_nn):
            local_feature[index] = region_layer(local_feature[index])
        local_feature = torch.cat(local_feature, dim=1)
        return local_feature + global_feature


class CrossSectionEncoder(nn.Module):
    """CSE: encode a cross-section SDF image with a frozen ResNet backbone."""

    def __init__(self, backbone_type="resnet18", weights="DEFAULT"):
        super().__init__()
        backbone_factory = {
            "resnet18": models.resnet18,
            "resnet34": models.resnet34,
            "resnet50": models.resnet50,
            "resnet101": models.resnet101,
            "resnet152": models.resnet152,
        }[backbone_type]
        resnet_model = backbone_factory(weights=weights)
        self.section_encoder = nn.Sequential(*list(resnet_model.children())[:-1])
        for parameter in self.section_encoder.parameters():
            parameter.requires_grad = False

        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 32, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(32, 1, kernel_size=3, padding=1)
        self.relu = nn.ReLU()

    def forward(self, section):
        section = torch.cat((section, section, section), dim=1)
        feature = self.section_encoder(section)
        feature = feature.view(-1, 1, 32, 16)

        identity = feature
        feature = self.relu(self.conv1(feature))
        feature = self.relu(self.conv2(feature))
        feature = self.relu(self.conv3(feature))
        feature = self.relu(self.conv4(feature))
        feature = self.relu(feature + identity)
        return feature.view(-1, 512, 1, 1)


class MotionParameterEncoder(nn.Module):
    """MPE: encode 6-DoF motion parameters into condition tokens."""

    def __init__(self, seq_length=60, emb_dim=64, motion_degrees=6):
        super().__init__()
        self.degrees = motion_degrees
        tokens_per_degree = seq_length // motion_degrees
        self.fc = nn.ModuleList(
            [nn.Conv1d(1, tokens_per_degree, 1) for _ in range(motion_degrees)]
        )
        self.emb_nn = nn.Linear(1, emb_dim)
        self.relu = nn.ReLU()

    def forward(self, motion_params):
        motion_params = self.relu(self.emb_nn(motion_params.transpose(1, 2)))
        motion_params = list(torch.chunk(motion_params, self.degrees, dim=1))
        for index, degree_layer in enumerate(self.fc):
            motion_params[index] = self.relu(degree_layer(motion_params[index]))
        return torch.cat(motion_params, dim=1)
