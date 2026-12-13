"""Run the offline adapter integrity and retry tests for both SnapRef v3 files."""
import unittest

if __package__:
    from . import test_role_kv_assets as adapters
else:
    import test_role_kv_assets as adapters


class SnapRefV3Assets(adapters.RoleKVAssets):
    asset_name = 'anima_snapref_v3'


class SnapRefV3FP8Assets(adapters.RoleKVAssets):
    asset_name = 'anima_snapref_v3_fp8'


class SnapRefRelease(unittest.TestCase):
    def test_v3_pins_match_upstream_sha256sums(self):
        for variant, digest in (
            ('v3', 'bb386052eb97e8339c26711c05d297fbd5e7e555dedf29ab2f01542b62bbc655'),
            ('v3_fp8', '453284ed07ca4ffc3e7f51ab1f141d8f08c8cd5e4341fdc74f65a292c209bec8'),
        ):
            with self.subTest(variant=variant):
                name = 'anima_snapref_' + variant
                spec = adapters.assets.CATALOG[name]
                self.assertEqual(spec['repo'], '0ppxnhximxr/snapref-v3')
                self.assertEqual(spec['revision'], 'b5afbafe78da7fe16aeb90deeba467005919811a')
                self.assertEqual(spec['file'], f'snapref_{variant}.safetensors')
                self.assertEqual(spec['sha256'], digest)
                self.assertEqual((spec['folder'], spec['subdir']), ('ipadapter', name))


if __name__ == '__main__':
    unittest.main()
