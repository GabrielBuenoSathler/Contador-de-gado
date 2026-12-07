import cv2
import numpy as np
import pytest

from gado_identifier.contagem_solo import ContadorLinhaSolo, RegistroSolo, coordenadas_linha


def test_linha_finita_direcional_e_sem_recontar_id():
    contador = ContadorLinhaSolo((0, 50, 100, 50))
    contador.atualizar(0, [(1, 40, 65), (2, 120, 65), (3, 50, 35)])
    contador.atualizar(.25, [(1, 40, 48), (2, 120, 48), (3, 50, 65)])
    contador.atualizar(.5, [(1, 40, 35), (2, 120, 35), (3, 50, 65)])
    contador.atualizar(.75, [(1, 40, 65)])
    contador.atualizar(1, [(1, 40, 35)])
    assert [evento.id for evento in contador.cruzamentos] == [1]


def test_oclusao_longa_na_linha_nao_gera_cruzamento():
    contador = ContadorLinhaSolo((0, 50, 100, 50))
    contador.atualizar(0, [(1, 40, 65)])
    contador.atualizar(10, [(1, 40, 35)])
    assert not contador.cruzamentos


@pytest.mark.parametrize("linha", ["0,0,0,0", "0,0,nan,1", "0,0,1", "-.1,0,1,1"])
def test_rejeita_linha_invalida(linha):
    with pytest.raises(ValueError):
        coordenadas_linha(linha)


def test_registro_reprojeta_um_ponto_de_solo_apos_translacao():
    rng = np.random.default_rng(77)
    referencia = rng.integers(0, 256, (240, 320, 3), dtype=np.uint8)
    movimento = np.float32([[1, 0, 15], [0, 1, -9]])
    quadro = cv2.warpAffine(referencia, movimento, (320, 240))
    registro = RegistroSolo()
    registro.atualizar(referencia)
    matriz = registro.atualizar(quadro)
    assert matriz is not None
    ponto = cv2.perspectiveTransform(np.array([[[175., 111.]]]), matriz)
    np.testing.assert_allclose(ponto, [[[160., 120.]]], atol=1)


def test_registro_acompanha_pan_continuo_com_referencia_recente():
    rng = np.random.default_rng(77)
    terreno = rng.integers(0, 256, (400, 1000, 3), dtype=np.uint8)
    registro = RegistroSolo()
    for quadro in range(18):
        deslocamento = quadro * 8
        imagem = terreno[:240, deslocamento:deslocamento + 320]
        matriz = registro.atualizar(imagem)
        assert matriz is not None
        observado = cv2.perspectiveTransform(np.array([[[100., 120.]]]), matriz)
        np.testing.assert_allclose(observado, [[[100. + deslocamento, 120.]]], atol=1)
    assert registro.falhas == 0
