"""Windowed entry point and offline diagnostics for the packaged application."""
import sys
import tempfile
import traceback
from pathlib import Path


def check_bundle(check_ai=False):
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
            # Verify the bundled LUT path and TIFF metadata writer too.
            from PIL import Image
            from photo_core import adjust_photo
            source = base/'dpi.png'
            Image.fromarray(image).save(source,dpi=(600,600))
            toned = adjust_photo(image,light={'grade':{'ev':5}})
            assert toned[80,80,0] > image[80,80,0]
            target = base/'dpi.tif'
            export_image(target,toned,'tiff',source=source)
            with Image.open(target) as saved:
                assert tuple(map(round,saved.info['dpi']))==(600,600)
            assert np.array_equal(load_rgb(target),toned)
            img16 = rotate_result(image.astype(np.uint16)*257,-1)
            path = base/'16-bit.jpg'
            export_image(path, img16, 'lossless')
            assert np.array_equal(load_rgb(path), img16)
            mask = np.zeros(image.shape[:2], np.uint8)
            mask[100:150, 81] = 255
            image[mask > 0] = 255
            if check_ai:
                from restoration import remove, propose, denoise
                sample=image[75:175,45:165].copy()
                selected=mask[75:175,45:165]
                output=remove(sample,selected,lambda _:None)
                assert np.array_equal(output[selected==0],sample[selected==0])
                assert output[45,36,0]<160
                found,_=propose(sample,50,True,True,True,True,lambda _:None)
                assert found.shape==sample.shape[:2]
                assert denoise(sample,30,lambda _:None).shape==sample.shape
                import ai_pack
                if all(ai_pack.extra_ready(name) for name in ai_pack.EXTRA_MODELS):
                    run=lambda name,pixels:ai_pack.infer(name,pixels,lambda _:None)
                    assert run('ddcolor',sample[:,:,0]).shape==sample.shape
                    assert run('realesrgan',sample).shape==(200,240,3)
                    faces=np.full((1,512,512,3),145,np.uint8)
                    assert run('gfpgan',faces).shape==faces.shape
            for method in ('telea', 'ns', 'biharmonic'):
                fixed = inpaint_image(image, mask, method=method)
                assert fixed[120, 81, 0] < 90, method
    finally:
        root.destroy()


if __name__ == '__main__':
    if sys.argv[1:] in (['--self-test'],['--self-test-ai']):
        try:
            check_bundle(sys.argv[1]=='--self-test-ai')
        except Exception:
            Path('photorect-self-test.log').write_text(traceback.format_exc(), encoding='utf-8')
            sys.exit(1)
    else:
        from photo_cleaner import main
        main()
