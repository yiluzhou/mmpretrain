# Copyright (c) OpenMMLab. All rights reserved.
import pytest
from mmengine.registry import Registry

from mmpretrain.utils.dependency import (register_multimodal_placeholder,
                                         satisfy_requirement)


def test_satisfy_requirement():
    assert satisfy_requirement('numpy')
    assert satisfy_requirement('numpy>=1.0')
    assert satisfy_requirement('numpy<1000')
    assert satisfy_requirement('numpy<=1000')
    assert not satisfy_requirement('numpy<1.0')
    assert not satisfy_requirement('numpy>1000')
    assert not satisfy_requirement('not-a-package-of-mmpretrain')


def test_multimodal_placeholder():
    registry = Registry('test')
    register_multimodal_placeholder(['ModelA', 'ModelB'], registry)
    # each placeholder names its own model
    with pytest.raises(ImportError, match='^ModelA requires'):
        registry.build(dict(type='ModelA'))
    with pytest.raises(ImportError, match='^ModelB requires'):
        registry.build(dict(type='ModelB'))
