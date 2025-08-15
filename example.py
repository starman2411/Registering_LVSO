from ImageRegistering import ImageRegistering as ir

# Путь к входному .mat файлу с данными гиперспектральной и панорамной съёмки
PATH_TO_MAT = "/Users/nikita/Documents/Урановые рудники/Сшивка/Улица 18 июля/Hyper_18-Jul-2025_11-35-20 a40.mat"


# Загружаем изображения из .mat файла:
# nir_image       — изображение в ближнем ИК диапазоне (NIR)
# vis_image       — изображение в видимом диапазоне
# rgb_pan_image   — цветное панорамное изображение
# NIR_BASE_SIZE   — эталонный размер для масштабирования
nir_image, vis_image, rgb_pan_image, NIR_BASE_SIZE = ir.load_images(
    PATH_TO_MAT
)

# Предобработка изображений, получение масок
nir_image, vis_image, pan_image_roi, nir_image_mask, vis_image_mask, pan_image_mask = (
    ir.preprocess_images(nir_image, vis_image, rgb_pan_image, NIR_BASE_SIZE)
)

# Визуализация всех трёх изображений с их масками
# show=False — не показываем на экране
# save=True — сохраняем в файл
ir.create_images_subplot(
    nir_image,
    vis_image,
    pan_image_roi,
    nir_image_mask,
    vis_image_mask,
    pan_image_mask,
    show=False,
    save=True,
)

# Наложение видимого изображения на БИК:
# align_images возвращает:
#   - выровненное изображение
#   - матрицу гомографии warp_VIS2NIR для последующего применения
#   - размер итогового изображения
VIS_on_NIR_image, _, warp_VIS2NIR, (NIR_width, NIR_height) = ir.align_images(
    vis_image,
    nir_image,
    vis_image_mask,
    nir_image_mask,
    homography_method=ir.HOMOGRAPHY_METHOD,
    keypoint_method=ir.KEYPOINT_METHOD,
    debug=False,
    maxFeatures=ir.MAX_FEATURES,
    keepPercent=ir.KEEP_PERCENT,
    mathcer_method=ir.MATCHER_METHOD,
)

# Наложение БИКа на панорамную камеру:
# align_images возвращает:
#   - выровненное изображение
#   - матрицу гомографии warp_NIR2PAN для последующего применения
#   - размер итогового изображения
NIR_on_PAN_ROI_image, _, warp_NIR2PAN, (PAN_width, PAN_height) = ir.align_images(
    nir_image,
    pan_image_roi,
    nir_image_mask,
    pan_image_mask,
    homography_method=ir.HOMOGRAPHY_METHOD,
    keypoint_method=ir.KEYPOINT_METHOD,
    debug=False,
    maxFeatures=ir.MAX_FEATURES,
    keepPercent=ir.KEEP_PERCENT,
    mathcer_method=ir.MATCHER_METHOD,
)
# Создаём GIF, переключающийся между NIR и VIS
ir.create_flicker_gif(
    [VIS_on_NIR_image, nir_image], "vis_nir.gif", show=False
)

# Применяем матрицу трансформации NIR→PAN к видимому изображению,
# чтобы получить его в координатах панорамной камеры
VIS_on_PAN_ROI_image = ir.warp_image(
    VIS_on_NIR_image, warp_NIR2PAN, (PAN_width, PAN_height)
)

# Создаём GIF, переключающийся между NIR, VIS и панорамой
ir.create_flicker_gif(
    [NIR_on_PAN_ROI_image, VIS_on_PAN_ROI_image, pan_image_roi], "pan_roi.gif", show=False
)

# Накладываем NIR и VIS на панораму:
#   base_panoram        — исходная панорама
#   panoram_with_nir    — панорама с наложением NIR
#   panoram_with_vis    — панорама с наложением VIS
base_panoram, panoram_with_nir, panoram_with_vis = ir.overlay_on_pan(
    rgb_pan_image, NIR_on_PAN_ROI_image, VIS_on_PAN_ROI_image
)

# Создаём GIF, показывающий последовательность:
# оригинал → панорама с NIR → панорама с VIS
ir.create_flicker_gif(
    [base_panoram, panoram_with_nir, panoram_with_vis], "pan.gif", show=False, fps=0.8
)
