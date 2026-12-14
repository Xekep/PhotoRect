"""Windowed entry point and offline diagnostics for the packaged application."""
import sys
import tempfile
import traceback
from pathlib import Path


def check_bundle():
    import numpy as np
    from tkinterdnd2 import TkinterDnD
    from photo_cleaner import PhotoRectApp
    from photo_core import export_image, load_rgb, inpaint_image, photo_quad_candidates, rotate_result
    import studio_ui

    root = TkinterDnD.Tk()
    root.withdraw()
    try:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            studio_ui.PREFERENCE = base/'theme.txt'
            app = PhotoRectApp(root)
            root.update_idletasks()
            assert app.left_canvas.winfo_exists()
            assert root.tk.call('package', 'present', 'tkdnd')
            image = np.full((360, 520, 3), 240, np.uint8)
            image[40:325, 32:240] = 70
            image[40:325, 275:485] = 110
            assert photo_quad_candidates(image)
            for mode, ext in [('png','png'), ('tiff','tif'), ('lossless','jpg'),
                              ('jpeg','jpg'), ('webp','webp')]:
                path = base/f'снимок.{ext}'
                export_image(path, image, mode)
                decoded = load_rgb(path)
                assert decoded.shape == image.shape
                if mode != 'jpeg':
                    assert np.array_equal(decoded, image), mode
            img16 = rotate_result(image.astype(np.uint16)*257,-1)
            path = base/'16-bit.jpg'
            export_image(path, img16, 'lossless')
            assert np.array_equal(load_rgb(path), img16)
            mask = np.zeros(image.shape[:2], np.uint8)
            mask[100:150, 81] = 255
            image[mask > 0] = 255
            for method in ('telea', 'ns', 'biharmonic'):
                fixed = inpaint_image(image, mask, method=method)
                assert fixed[120, 81, 0] < 90, method
    finally:
        root.destroy()


if __name__ == '__main__':
    if sys.argv[1:] == ['--self-test']:
        try:
            check_bundle()
        except Exception:
            Path('photorect-self-test.log').write_text(traceback.format_exc(), encoding='utf-8')
            sys.exit(1)
    else:
        from photo_cleaner import main
        main()
