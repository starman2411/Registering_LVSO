"""
Модуль регистрации изображений
==============================

Данный модуль предоставляет набор инструментов для:
- Загрузки данных из MATLAB-файлов (.mat);
- Предобработки изображений (суммирование каналов, нормализация, обрезка, выравнивание гистограммы и т.д.);
- Выравнивания изображений (регистрация) по ключевым точкам;
- Создания GIF-анимаций, сравнительных субплотов;
- Наложения NIR и VIS изображений на панорамное.

"""

import cv2
import imageio.v2 as imageio
import imutils
import IPython.display
import matplotlib.pyplot as plt
import numpy as np
import scipy
from IPython.display import display
from skimage import exposure, filters, morphology


class ImageRegistering:
    """
    Класс для загрузки, предобработки и регистрации изображений NIR, VIS и панорамной камеры.

    Атрибуты
    --------
    PANORAM_ROI : list[int]
        Область интереса (ROI) для панорамного изображения в формате [x_start, x_end, y_start, y_end].
    MAX_FEATURES : int
        Максимальное количество ключевых точек для детектора.
    KEEP_PERCENT : float
        Процент лучших совпадений, которые будут сохранены после сопоставления ключевых точек.
    MATCHER_METHOD : int
        Метод сопоставления дескрипторов (константа OpenCV).
    KEYPOINT_METHOD : callable
        Метод детектирования ключевых точек (фабрика OpenCV).
    HOMOGRAPHY_METHOD : int
        Метод вычисления гомографии (константа OpenCV, например cv2.RANSAC).
    """

    PANORAM_ROI = [0, 0 + 1920, 250, 250 + 600]
    MAX_FEATURES = 3000
    KEEP_PERCENT = 0.2
    MATCHER_METHOD = cv2.DESCRIPTOR_MATCHER_BRUTEFORCE_HAMMING
    KEYPOINT_METHOD = cv2.AKAZE_create
    # KEYPOINT_METHOD = cv2.xfeatures2d.SURF_create
    # KEYPOINT_METHOD = cv2.ORB_create
    HOMOGRAPHY_METHOD = cv2.RANSAC

    @staticmethod
    def load_images(path_to_mat_file: str):
        """
        Загружает изображения NIR, VIS и панорамное из MATLAB-файла (.mat).

        Параметры
        ---------
        path_to_mat_file : str
            Путь к .mat-файлу, содержащему структуру 'Lib1' с полями 'ImageNir', 'ImageVis', 'Panoram'.

        Возвращает
        ----------
        nir : np.ndarray
            NIR-изображение.
        vis : np.ndarray
            Изображение в видимом диапазоне.
        pan : np.ndarray
            Панорамное изображение.
        NIR_BASE_SIZE : tuple[int, int]
            Базовый размер для приведения NIR/VIS изображений.

        Исключения
        ----------
        ValueError
            Если ширина NIR-изображения не соответствует ожидаемым значениям (300 или 600).
        """
        mat = scipy.io.loadmat(path_to_mat_file)
        nir = mat["Lib1"]["ImageNir"][0][0]
        vis = mat["Lib1"]["ImageVis"][0][0]
        pan = mat["Lib1"]["Panoram"][0][0]
        if nir.shape[1] == 600:
            NIR_BASE_SIZE = (1660, 506)
        if nir.shape[1] == 300:
            NIR_BASE_SIZE = (830, 506)
        else:
            raise ValueError("Неизвестная ширина NIR-изображения")
        return nir, vis, pan, NIR_BASE_SIZE

    @staticmethod
    def preprocess_images(
        nir: np.ndarray,
        vis: np.ndarray,
        pan: np.ndarray,
        NIR_BASE_SIZE: tuple[int, int],
    ):
        """Проводит полную цепочку предобработки изображений"""
        nir_image, vis_image, pan_image = (
            ImageRegistering.sum_image(nir),
            ImageRegistering.sum_image(vis),
            ImageRegistering.sum_image(pan),
        )  # Суммирование (делаем панхром)
        nir_image, vis_image, pan_image = (
            ImageRegistering.clip_image(nir_image),
            ImageRegistering.clip_image(vis_image),
            ImageRegistering.clip_image(pan_image),
        )  # Убираем отрицательные значения
        nir_image, vis_image, pan_image = (
            ImageRegistering.scale1(nir_image),
            ImageRegistering.scale1(vis_image),
            ImageRegistering.scale1(pan_image),
        )  # Приводим к диапазону 0-1
        nir_image, vis_image, pan_image_roi = (
            ImageRegistering.resize_image(nir_image, NIR_BASE_SIZE),
            ImageRegistering.resize_image(vis_image, NIR_BASE_SIZE),
            ImageRegistering.crop_image(pan_image, ImageRegistering.PANORAM_ROI),
        )  # Приводим к одному размеру (пространство)
        nir_image, vis_image, pan_image_roi = (
            ImageRegistering.scale1(nir_image),
            ImageRegistering.scale1(vis_image),
            ImageRegistering.scale1(pan_image_roi),
        )  # Приводим к диапазону 0-1 (Может выйти за пределы из-за resize)
        nir_image, vis_image, pan_image_roi = (
            ImageRegistering.equalize_image(nir_image),
            ImageRegistering.equalize_image(vis_image),
            ImageRegistering.equalize_image(pan_image_roi),
        )  # Выравниваем гистограмму
        nir_image, vis_image, pan_image_roi = (
            ImageRegistering.scale255(nir_image),
            ImageRegistering.scale255(vis_image),
            ImageRegistering.scale255(pan_image_roi),
        )  # Получаем grayscale для отображения
        # nir_panchrome_path, vis_panchrome_path, pan_panchrome_path = save_png(nir_image, 'nir_panchrome.png'), save_png(vis_image, 'vis_panchrome.png'), save_png(pan_image_roi, 'pan_panchrome.png') # Получаем grayscale для отображения

        nir_image_mask, vis_image_mask, pan_image_mask = (
            ImageRegistering.otsu(nir_image),
            ImageRegistering.otsu(vis_image),
            ImageRegistering.otsu(pan_image_roi),
        )  # Применяем метод Оцу (бинаризация)
        # nir_mask_path, vis_mask_path, pan_mask_path = save_png(nir_image_mask, 'nir_mask.png'), save_png(vis_image_mask, 'vis_mask.png'), save_png(pan_image_mask, 'pan_mask.png') # Получаем grayscale для отображения

        return (
            nir_image,
            vis_image,
            pan_image_roi,
            nir_image_mask,
            vis_image_mask,
            pan_image_mask,
        )

    @staticmethod
    def sum_image(im: np.ndarray) -> np.ndarray:
        """Суммирует каналы изображения."""
        return im.sum(axis=2)

    @staticmethod
    def clip_image(im: np.ndarray) -> np.ndarray:
        """Заменяет отрицательные значения на нули."""
        return np.clip(im, a_min=0, a_max=None)

    @staticmethod
    def scale1(im: np.ndarray) -> np.ndarray:
        """Нормализует изображение в диапазон [0, 1]."""
        return (im / im.max()).astype(np.float64)

    @staticmethod
    def resize_image(im: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        """Изменяет размер изображения."""
        return cv2.resize(im, dsize=size, interpolation=cv2.INTER_CUBIC)

    @staticmethod
    def crop_image(im: np.ndarray, ROI: list[int]) -> np.ndarray:
        """Обрезает изображение по заданной области ROI."""
        return im[ROI[2] : ROI[3], ROI[0] : ROI[1]]

    @staticmethod
    def equalize_image(im: np.ndarray) -> np.ndarray:
        """Применяет адаптивное выравнивание гистограммы."""
        return exposure.equalize_adapthist(im, clip_limit=0.03)

    @staticmethod
    def scale255(im: np.ndarray) -> np.ndarray:
        """Масштабирует изображение в диапазон [0, 255] и преобразует в uint8."""
        return (im / im.max() * 255).astype(np.uint8)

    @staticmethod
    def otsu(im: np.ndarray) -> np.ndarray:
        """Бинаризация методом Оцу с удалением мелких объектов."""
        threshold = filters.threshold_otsu(im)
        binary = im > threshold
        binary_clean = morphology.remove_small_holes(binary, area_threshold=64)
        binary_clean = morphology.remove_small_objects(binary, min_size=64)
        return (binary_clean * 255).astype(np.uint8)

    @staticmethod
    def save_png(im, path, BGRA2RGBA=False):
        """Сохраняет изображение в PNG."""
        if BGRA2RGBA:
            im = cv2.cvtColor(im, cv2.COLOR_BGRA2RGBA)
        cv2.imwrite(path, im)
        return path

    @staticmethod
    def create_flicker_gif(
        images: list[np.ndarray], path_to_save: str, show: bool = True, fps: float = 2
    ):
        """Создаёт GIF-анимацию из списка изображений."""
        imageio.mimsave(path_to_save, images, fps=fps, loop=0)
        if show:
            display(IPython.display.Image(filename=path_to_save))

    @staticmethod
    def create_images_subplot(
        nir_image: np.ndarray,
        vis_image: np.ndarray,
        pan_image: np.ndarray,
        nir_image_mask: np.ndarray,
        vis_image_mask: np.ndarray,
        pan_image_mask: np.ndarray,
        show: bool = True,
        save: bool = False,
        path_to_save: str = "subplot_images.png",
    ):
        """Отображает сравнительный набор изображений (панхром и маски)."""
        fig, axes = plt.subplots(2, 3, figsize=(14, 6))
        axes[0, 0].imshow(nir_image, cmap="gray")
        axes[0, 0].set_title("Панхром (БИК)")
        axes[0, 0].axis("off")

        axes[0, 1].imshow(vis_image, cmap="gray")
        axes[0, 1].set_title("Панхром (Видимый)")
        axes[0, 1].axis("off")

        axes[0, 2].imshow(pan_image, cmap="gray")
        axes[0, 2].set_title("Панхром (Панорамная)")
        axes[0, 2].axis("off")

        axes[1, 0].imshow(nir_image_mask, cmap="gray")
        axes[1, 0].set_title("Маска камней (БИК)")
        axes[1, 0].axis("off")

        axes[1, 1].imshow(vis_image_mask, cmap="gray")
        axes[1, 1].set_title("Маска камней (Видимый)")
        axes[1, 1].axis("off")

        axes[1, 2].imshow(pan_image_mask, cmap="gray")
        axes[1, 2].set_title("Маска камней (Панорамная)")
        axes[1, 2].axis("off")

        plt.tight_layout()
        if save:
            plt.savefig(path_to_save, dpi=300)
        if show:
            plt.show()
        plt.close(fig)

    @staticmethod
    def align_images(
        imageA: np.ndarray,
        imageB: np.ndarray,
        maskA: np.ndarray = None,
        maskB: np.ndarray = None,
        maxFeatures: int = 500,
        keepPercent: float = 0.2,
        debug: bool = False,
        keypoint_method=cv2.ORB_create,
        mathcer_method=cv2.DESCRIPTOR_MATCHER_BRUTEFORCE_HAMMING,
        homography_method=cv2.RANSAC,
    ):
        """
        Выравнивает imageA относительно imageB по ключевым точкам.
        """
        if maskA is None:
            maskA = cv2.threshold(imageA, 1, 255, cv2.THRESH_BINARY)[1]
        if maskB is None:
            maskB = cv2.threshold(imageB, 1, 255, cv2.THRESH_BINARY)[1]

        if keypoint_method == cv2.ORB_create:
            keypoint_method_handler = keypoint_method(maxFeatures)
        elif keypoint_method == cv2.AKAZE_create:
            keypoint_method_handler = keypoint_method()
        elif keypoint_method == cv2.xfeatures2d.SURF_create:
            keypoint_method_handler = keypoint_method(400)
        else:
            keypoint_method_handler = keypoint_method()

        (kpsA, descsA) = keypoint_method_handler.detectAndCompute(imageA, maskA)
        (kpsB, descsB) = keypoint_method_handler.detectAndCompute(imageB, maskB)

        if len(kpsA) == 0 or len(kpsB) == 0:
            raise ValueError("Не найдено ключевых точек")

        method = mathcer_method
        matcher = cv2.DescriptorMatcher_create(method)
        matches = matcher.match(descsA, descsB, None)

        matches = sorted(matches, key=lambda x: x.distance)
        keep = int(len(matches) * keepPercent)
        matches = matches[:keep]

        ptsA = np.zeros((len(matches), 2), dtype="float")
        ptsB = np.zeros((len(matches), 2), dtype="float")

        for i, m in enumerate(matches):
            ptsA[i] = kpsA[m.queryIdx].pt
            ptsB[i] = kpsB[m.trainIdx].pt

        (H, mask) = cv2.findHomography(ptsA, ptsB, method=homography_method)

        (h, w) = imageB.shape[:2]

        aligned = cv2.warpPerspective(imageA, H, (w, h), flags=cv2.INTER_LANCZOS4)

        if debug:
            matchedVis = cv2.drawMatches(imageA, kpsA, imageB, kpsB, matches, None)
            matchedVis = imutils.resize(matchedVis, width=1000)
            return aligned, matchedVis, H, (w, h)
        else:
            return aligned, None, H, (w, h)

    @staticmethod
    def warp_image(
        im: np.ndarray, H: np.ndarray, target_size: tuple[int, int]
    ) -> np.ndarray:
        """Применяет матрицу гомографии H к изображению."""
        return cv2.warpPerspective(im, H, target_size, flags=cv2.INTER_LANCZOS4)

    @staticmethod
    def overlay_on_pan(
        rgb_image: np.ndarray, nir_on_roi: np.ndarray, vis_on_roi: np.ndarray
    ):
        """Накладывает NIR и VIS изображения на панорамное."""
        NIR_on_PAN = np.zeros(rgb_image.shape)
        VIS_on_PAN = np.zeros(rgb_image.shape)
        NIR_on_PAN[..., :3][
            ImageRegistering.PANORAM_ROI[2] : ImageRegistering.PANORAM_ROI[3],
            ImageRegistering.PANORAM_ROI[0] : ImageRegistering.PANORAM_ROI[1],
        ] = np.repeat(nir_on_roi[..., None], 3, axis=2)
        VIS_on_PAN[..., :3][
            ImageRegistering.PANORAM_ROI[2] : ImageRegistering.PANORAM_ROI[3],
            ImageRegistering.PANORAM_ROI[0] : ImageRegistering.PANORAM_ROI[1],
        ] = np.repeat(vis_on_roi[..., None], 3, axis=2)

        base_panoram = cv2.cvtColor(rgb_image, cv2.COLOR_BGR2BGRA)
        panoram_with_nir = base_panoram.copy()
        panoram_with_vis = base_panoram.copy()

        overlay_nir = cv2.cvtColor(NIR_on_PAN.astype(np.uint8), cv2.COLOR_BGR2BGRA)
        mask_nir = np.any(overlay_nir[:, :, :3] != [0, 0, 0], axis=-1)

        overlay_vis = cv2.cvtColor(VIS_on_PAN.astype(np.uint8), cv2.COLOR_BGR2BGRA)
        mask_vis = np.any(overlay_vis[:, :, :3] != [0, 0, 0], axis=-1)

        panoram_with_nir[mask_nir] = overlay_nir[mask_nir]
        panoram_with_vis[mask_vis] = overlay_vis[mask_vis]

        return base_panoram, panoram_with_nir, panoram_with_vis
