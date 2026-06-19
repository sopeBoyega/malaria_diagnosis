"""Small ResNet implementation compatible with PyImageSearch-style imports."""

from tensorflow.keras import backend as K
from tensorflow.keras.layers import Activation
from tensorflow.keras.layers import Add
from tensorflow.keras.layers import AveragePooling2D
from tensorflow.keras.layers import BatchNormalization
from tensorflow.keras.layers import Conv2D
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Flatten
from tensorflow.keras.layers import Input
from tensorflow.keras.models import Model
from tensorflow.keras.regularizers import l2



class ResNet:
    """Build a configurable residual network for image classification."""

    @staticmethod
    def residual_module(
        data,
        filters,
        stride,
        chan_dim,
        red=False,
        reg=1e-4,
        bn_eps=2e-5,
        bn_mom=0.9,
    ):
        shortcut = data

        bn1 = BatchNormalization(axis=chan_dim, epsilon=bn_eps, momentum=bn_mom)(data)
        act1 = Activation("relu")(bn1)
        conv1 = Conv2D(
            int(filters * 0.25),
            (1, 1),
            use_bias=False,
            kernel_regularizer=l2(reg),
        )(act1)

        bn2 = BatchNormalization(axis=chan_dim, epsilon=bn_eps, momentum=bn_mom)(conv1)
        act2 = Activation("relu")(bn2)
        conv2 = Conv2D(
            int(filters * 0.25),
            (3, 3),
            strides=stride,
            padding="same",
            use_bias=False,
            kernel_regularizer=l2(reg),
        )(act2)

        bn3 = BatchNormalization(axis=chan_dim, epsilon=bn_eps, momentum=bn_mom)(conv2)
        act3 = Activation("relu")(bn3)
        conv3 = Conv2D(filters, (1, 1), use_bias=False, kernel_regularizer=l2(reg))(act3)

        if red:
            shortcut = Conv2D(filters, (1, 1), strides=stride, use_bias=False)(act1)

        return Add()([conv3, shortcut])

    @staticmethod
    def build(
        width,
        height,
        depth,
        classes,
        stages,
        filters,
        reg=1e-4,
        bn_eps=2e-5,
        bn_mom=0.9,
        dataset="channels_last",
    ):
        input_shape = (height, width, depth)
        chan_dim = -1

        if K.image_data_format() == "channels_first":
            input_shape = (depth, height, width)
            chan_dim = 1

        inputs = Input(shape=input_shape)
        x = BatchNormalization(axis=chan_dim, epsilon=bn_eps, momentum=bn_mom)(inputs)
        x = Conv2D(filters[0], (3, 3), use_bias=False, padding="same", kernel_regularizer=l2(reg))(x)

        for i, stage in enumerate(stages):
            stride = (1, 1) if i == 0 else (2, 2)
            x = ResNet.residual_module(
                x,
                filters[i + 1],
                stride,
                chan_dim,
                red=True,
                bn_eps=bn_eps,
                bn_mom=bn_mom,
            )

            for _ in range(stage - 1):
                x = ResNet.residual_module(
                    x,
                    filters[i + 1],
                    (1, 1),
                    chan_dim,
                    bn_eps=bn_eps,
                    bn_mom=bn_mom,
                )

        x = BatchNormalization(axis=chan_dim, epsilon=bn_eps, momentum=bn_mom)(x)
        x = Activation("relu")(x)
        x = AveragePooling2D((8, 8))(x)
        x = Flatten()(x)
        x = Dense(classes, kernel_regularizer=l2(reg))(x)
        x = Activation("softmax")(x)

        return Model(inputs, x, name="resnet")

