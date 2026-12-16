import importlib
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
p = importlib.import_module(ROOT.name + '.pose_pipe')
b = importlib.import_module(ROOT.name + '.character_builder')
m = importlib.import_module(ROOT.name + '.metadata')
s = importlib.import_module(ROOT.name + '.pose3d')


class Model:
    def __init__(self, count=28):
        self.model_options = {}
        self.count = count

    def clone(self):
        other = Model(self.count)
        other.model_options = dict(self.model_options)
        return other

    def get_model_object(self, _):
        return NS(blocks=[None] * self.count)


class PipePoseTests(unittest.TestCase):
    def plan(self, **values):
        return json.dumps(dict(scene=s.default_scene(), mode='auto', strength=1., start=0., end=1., **values))

    def test_builder_has_no_model_inputs_and_keeps_output_indices(self):
        node = importlib.import_module(ROOT.name + '.pose3d_node').RSMultiCharacterPose3D
        schema = node.INPUT_TYPES()
        for group in ('required', 'optional'):
            self.assertFalse({'model', 'vae', 'model_patch'} & schema[group].keys())
        self.assertEqual(node.RETURN_NAMES[0], 'building_pipe')
        self.assertEqual(node.RETURN_NAMES[5], 'pose_image')
        self.assertIn('pose_control', schema['optional'])

    def test_invalid_interval_and_nonfinite_strength_rejected(self):
        for field, value in [('strength', float('nan')), ('start', True), ('end', 0.)]:
            plan = json.loads(self.plan());plan[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):p.pipe_pose_settings(plan)

    def test_action_tags_roundtrip_and_merge_without_duplication(self):
        plan = json.loads(self.plan())
        plan['scene']['action_tags'] = ['helping someone up', 'On_one_knee', 'on one knee']
        built = b.update_slot(b.BuildPipe(pose3d_json=json.dumps(plan), prompt_count=1),
                              1, kind='character', prompt='blue jacket')
        restored = m.pipe_from_record(m.pipe_record(b.finalize(built)))
        base = '(on one knee, outdoors:1.1), soft light'
        for mode in ('auto', 'masks_only'):
            restored_plan = json.loads(restored.pose3d_json)
            restored_plan['mode'] = mode
            _, status = p.apply_pipe_pose(Model(), None, NS(pose3d_json=json.dumps(restored_plan)),
                                          'SDXL', 768, 1024)
            tags = status['action_tags']
            self.assertEqual(tags, ['helping someone up', 'On one knee'])
            effective = p.append_pose_actions(base, tags)
            self.assertEqual(effective, base + ', helping someone up')
            self.assertEqual(p.append_pose_actions(effective, tags), effective)
            self.assertEqual(p.append_pose_actions(base, []), base)
        for invalid in ('kneeling', ['(kneeling:2)'], ['walking, kneeling'], ['_']):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                s.read_scene(dict(plan['scene'], action_tags=invalid))

    def test_scene_wildcard_filters_and_keeps_pose_camera_tags_together(self):
        node_module = importlib.import_module(ROOT.name + '.pose3d_node')
        library = importlib.import_module(ROOT.name + '.pose_library')
        node = node_module.RSMultiCharacterPose3D()
        scene = dict(node_module.default_scene(), width=192, height=160)
        camera = dict(scene['camera'], position=[.3, 1.15, 4.1])
        selected = dict(scene, camera=camera, action_tags=['leaning forward'])
        offscreen = dict(scene, people=[scene['people'][0], dict(scene['people'][1], position=[9, 0, 0])])
        rows = [dict(id='outside', rating='S', scene=offscreen), dict(id='inside', rating='S', scene=selected),
                dict(id='different-rating', rating='G', scene=scene),
                dict(id='different-count', rating='S', scene=dict(scene, people=scene['people'][:1]))]
        with (TemporaryDirectory() as path,
              patch.object(library, 'library_directories', return_value=[Path(path)]),
              patch.object(library, 'BUNDLED_SCENES', Path(path) / 'empty')):
            catalogue = Path(path) / 'scene-presets.json'
            catalogue.write_text(json.dumps(dict(schema='rs.pose-scene-library.v1', scenes=rows)))
            self.assertEqual([x['id'] for x in library.shuffled_scenes('__pose/2/S__', 0)], ['outside', 'inside'])
            result = node.apply(json.dumps(dict(scene, width=224)), scene_wildcard='__pose/2/S__', scene_seed=0)
            preview = result['ui']['pose3d'][0]
            self.assertEqual(preview['preset']['id'], 'inside')
            self.assertEqual([m['number'] for m in preview['masks']], [1, 2])
            resolved = json.loads(result['result'][0].pose3d_json)['scene']
            self.assertEqual(resolved, preview['scene'])
            self.assertEqual(resolved, dict(selected, width=224))
            self.assertIsNone(node.IS_CHANGED(scene_wildcard=''))
            self.assertTrue(math.isnan(node.IS_CHANGED(scene_wildcard='__pose/2/S__')))
            self.assertTrue(math.isnan(node.IS_CHANGED(scene_wildcard=None, scene_seed=0)))
            stamp = node.IS_CHANGED(scene_wildcard='__pose/2/S__', scene_seed=0)
            self.assertEqual(stamp, node.IS_CHANGED(scene_wildcard='__pose/2/S__', scene_seed=0))
            with self.assertRaisesRegex(ValueError, 'No local scenes'):
                library.shuffled_scenes('__pose/3/S__', 0)
            with self.assertRaisesRegex(ValueError, 'Use __pose'):
                library.shuffled_scenes('__pose/2/X__', 0)
            catalogue.write_text(json.dumps(dict(schema='rs.pose-scene-library.v1', scenes=rows[1:2])))
            self.assertNotEqual(stamp, node.IS_CHANGED(scene_wildcard='__pose/2/S__', scene_seed=0))
            self.assertEqual([x['id'] for x in library.shuffled_scenes('__pose/2/all__', 0)], ['inside'])

    def test_random_scene_body_overrides_change_guides_and_preserve_preset(self):
        node_module = importlib.import_module(ROOT.name + '.pose3d_node')
        library = importlib.import_module(ROOT.name + '.pose_library')
        node = node_module.RSMultiCharacterPose3D()
        scene = dict(node_module.default_scene(), width=192, height=160, action_tags=['standing'])
        first, second = scene['people']
        scene['people'] = [dict(first, id=6, body_type='teen'), dict(second, id=9)]
        with (TemporaryDirectory() as path,
              patch.object(library, 'library_directories', return_value=[Path(path)]),
              patch.object(library, 'BUNDLED_SCENES', Path(path) / 'empty')):
            catalogue = Path(path) / 'scene-presets.json'
            catalogue.write_text(json.dumps(dict(schema='rs.pose-scene-library.v1',
                                                scenes=[dict(id='pose', rating='G', scene=scene)])))

            def run(suffix):
                return node.apply(json.dumps(scene), scene_wildcard=f'__pose/2/G{suffix}__', scene_seed=7)

            original = run('')
            overridden = run('/adult,child')
            resolved = overridden['ui']['pose3d'][0]['scene']
            self.assertEqual(resolved['action_tags'], scene['action_tags'])
            self.assertEqual(resolved['camera'], scene['camera'])
            self.assertEqual([person['id'] for person in resolved['people']], [6, 9])
            self.assertNotIn('body_type', resolved['people'][0])
            self.assertEqual(resolved['people'][1]['body_type'], 'child')
            for before, after in zip(scene['people'], resolved['people'], strict=True):
                self.assertEqual(after['joints'], before['joints'])
                self.assertAlmostEqual(library.mhr.mannequin(before)[0][:, 1].min(),
                                       library.mhr.mannequin(after)[0][:, 1].min())
            self.assertFalse(original['result'][2].equal(overridden['result'][2]))
            self.assertFalse(original['result'][5].equal(overridden['result'][5]))
            mixed = run('/preset,child')['ui']['pose3d'][0]['scene']
            self.assertEqual(mixed['people'][0], original['ui']['pose3d'][0]['scene']['people'][0])
            self.assertEqual(run('')['ui']['pose3d'][0]['scene'], original['ui']['pose3d'][0]['scene'])
            for suffix in ('/child', '/adult,teen,child', '/adult,unknown'):
                with self.subTest(suffix=suffix), self.assertRaisesRegex(ValueError, 'valid body type'):
                    run(suffix)

    def test_bundled_catalogue_and_personal_scenes(self):
        library = importlib.import_module(ROOT.name + '.pose_library')
        with TemporaryDirectory() as path, patch.object(library, 'library_directories', return_value=[Path(path)]):
            shipped = library.read_library()
            self.assertEqual(shipped['warnings'], [])
            self.assertEqual(len(shipped['scenes']), 800)
            for rating in ('G', 'S'):
                for count, expected in ((1, 150), (2, 150), (3, 100)):
                    self.assertEqual(len(library.shuffled_scenes(f'__pose/{count}/{rating}__', 0)), expected)
            for rating in ('Q', 'E'):
                with self.assertRaisesRegex(ValueError, 'No local scenes'):
                    library.shuffled_scenes(f'__pose/1/{rating}__', 0)

            sample = library.shuffled_scenes('__pose/1/G__', 0)[0]
            rows = [dict(sample, name='My override'),
                    dict(sample, id='my-q-scene', rating='Q'),
                    dict(sample, id='my-e-scene', rating='E')]
            (Path(path) / 'scene-presets.json').write_text(json.dumps({
                'schema': 'rs.pose-scene-library.v1', 'scenes': rows}), encoding='utf-8')
            merged = library.read_library()
            self.assertEqual(merged['warnings'], [])
            self.assertEqual(len(merged['scenes']), 802)
            self.assertEqual(merged['scenes'][0]['name'], 'My override')
            for rating in ('Q', 'E'):
                self.assertEqual(library.shuffled_scenes(f'__pose/1/{rating}__', 0), [rows[1 if rating == 'Q' else 2]])

    def test_pose_adapter_choice_and_snapref(self):
        import torch
        refs = importlib.import_module(ROOT.name + '.image_reference')
        ref = refs.RSMultiCharacterReference().apply(torch.zeros(1, 32, 24, 3), anima_method='snapref_char')[0].slots[0].reference
        self.assertEqual(ref.mode, 'char')
        pipe = NS(characters=(NS(reference=ref),))
        self.assertFalse(p.incompatible_pose_references(Model(), pipe, 'Anima'))
        self.assertTrue(p.incompatible_pose_references(Model(), pipe, 'MOSS'))
        self.assertEqual(p.pipe_pose_settings(self.plan())['anima_pose_model'], 'outline_7000')
        self.assertEqual(p.pipe_pose_settings(self.plan(anima_pose_model='shaded_6200'))['anima_pose_model'], 'shaded_6200')
        with self.assertRaisesRegex(ValueError, 'shaded_6200'):
            p.pipe_pose_settings(self.plan(anima_pose_model='wrong'))

    def test_pipe_order_and_context_roundtrip(self):
        plan = self.plan()
        geometry = b.BuildPipe(pose3d_json=plan, prompt_count=1)
        before = b.update_slot(geometry, 1, kind='character', prompt='girl')
        prompt = b.update_slot(b.BuildPipe(prompt_count=1), 1, kind='character', prompt='girl')
        after = b.replace(prompt, pose3d_json=plan)
        for pipe in (before, after):
            context = b.finalize(pipe)
            self.assertEqual(context.pose3d_json, plan)
            restored = m.pipe_from_record(m.pipe_record(context))
            self.assertEqual(json.loads(restored.pose3d_json), p.pipe_pose_settings(plan))
            self.assertEqual(b.finalize(importlib.import_module(ROOT.name + '.pipe_compat').building_pipe(restored)).pose3d_json, restored.pose3d_json)

    def test_disabled_and_unsupported_paths_never_load(self):
        assets = importlib.import_module(ROOT.name + '.reference_assets')
        with patch.object(assets, '_verified_adapter') as download:
            for mode, strength, family, count in [('masks_only',1,'Anima',28), ('auto',0,'Anima',28),
                                                ('auto',1,'Anima',40), ('auto',1,'SDXL',28)]:
                plan=json.loads(self.plan());plan.update(mode=mode,strength=strength)
                model=Model(count);pipe=NS(pose3d_json=json.dumps(plan),characters=())
                result,status=p.apply_pipe_pose(model,None,pipe,family,768,1024)
                self.assertIs(result,model);self.assertFalse(status['applied'])
            download.assert_not_called()

    def test_scene_routes_deferred_and_clones_model(self):
        for family in ('Krea2','MOSS'):
            model=Model();pipe=NS(pose3d_json=self.plan(),characters=())
            work,status=p.apply_pipe_pose(model,'vae',pipe,family,768,1024)
            self.assertIsNot(work,model);self.assertEqual(model.model_options,{})
            self.assertTrue(status['applied']);self.assertEqual(work.model_options['rs_3d_pose']['family'],family)

    def test_conflicts_rejected_before_download(self):
        assets=importlib.import_module(ROOT.name+'.reference_assets')
        with patch.object(assets,'_verified_adapter') as download:
            model=Model();pipe=NS(pose3d_json=self.plan(),characters=(NS(reference=NS(strength=1.)),))
            with self.assertRaisesRegex(ValueError,'Cosmos'):
                p.apply_pipe_pose(model,None,pipe,'Anima',768,1024,cosmos=True)
            with self.assertRaisesRegex(ValueError,'SnapRef or Reference Frame v2'):p.apply_pipe_pose(model,None,pipe,'Anima',768,1024)
            pipe.characters=();model.model_options['rs_3d_pose']={"family":"MOSS"}
            with self.assertRaisesRegex(ValueError,'already patched'):p.apply_pipe_pose(model,None,pipe,'Anima',768,1024)
            model.model_options={'rs_progressive_scale':.5}
            with self.assertRaisesRegex(ValueError,'full resolution'):p.apply_pipe_pose(model,None,pipe,'MOSS',768,1024)
            download.assert_not_called()


if __name__ == '__main__':unittest.main()
