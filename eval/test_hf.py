"""Release-loader and runner regressions; no network or provider credits needed."""
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

import hf_loader as loader
import run_hf as runner


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


@pytest.fixture
def release(tmp_path, monkeypatch):
    monkeypatch.setattr(loader, 'EXPECTED', {'men': 2, 'women': 1})
    monkeypatch.setattr(loader, 'EXPECTED_TOTAL', 3)
    manifest = []
    for split, count in loader.EXPECTED.items():
        gt, options = [], []
        for i in range(count):
            uid = f'{split}_event_{i}'
            base = tmp_path / 'data' / split / uid
            (base / 'frames').mkdir(parents=True)
            for name in ['anon_map.png', 'decision.png', 'frames/f01.jpg', 'frames/f02.jpg']:
                Image.new('RGB', (8, 8), 'blue').save(base / name)
            (base / 'clip.mp4').write_bytes(b'nonempty video fixture')
            manifest.append(dict(uid=uid, split=split,
                                 map=str((base / 'anon_map.png').relative_to(tmp_path)),
                                 clip=str((base / 'clip.mp4').relative_to(tmp_path)), n_frames=2,
                                 decision=str((base / 'decision.png').relative_to(tmp_path))))
            gt.append(dict(uid=uid, stratum='low_vaep', astar_letter='A',
                           human_letter='A', V_optimal=.9, V_human=.9, attack_dir='left_to_right'))
            for a, v in [('A', .1), ('B', .3), ('SHOOT', .3)]:
                options.append(dict(uid=uid, action=a, ev=v))
        write_csv(tmp_path / 'answer_key' / f'{split}_ground_truth.csv', gt)
        write_csv(tmp_path / 'answer_key' / f'{split}_options.csv', options)
    write_csv(tmp_path / 'manifest.csv', manifest)
    return tmp_path


def test_complete_release_and_options_only_scoring(release):
    events = loader.load_hf_events(release)
    assert len(events) == 3
    e = events[0]
    assert e.score('A')['regret'] == pytest.approx(.2)
    assert not e.score('A')['correct']
    assert e.score('B')['correct'] and e.score('SHOOT')['correct']
    assert sum(e.score(a)['skill'] for a in e.options) == pytest.approx(0)
    assert not e.score(None)['valid']
    assert not e.score(None)['correct']


def test_missing_clips_are_allowed(release):
    for p in release.glob('data/*/*/clip.mp4'):
        p.unlink()
    events = loader.load_hf_events(release)
    assert len(events) == 3 and all(e.clip is None for e in events)


@pytest.mark.parametrize('damage', ['short_frames', 'empty_clip', 'corrupt_map', 'duplicate', 'missing_key'])
def test_strict_loader_rejects_damage(release, damage):
    base = release / 'data/men/men_event_0'
    if damage == 'short_frames':
        (base / 'frames/f02.jpg').unlink()
    elif damage == 'empty_clip':
        (base / 'clip.mp4').write_bytes(b'')
    elif damage == 'corrupt_map':
        (base / 'anon_map.png').write_bytes(b'not an image')
    elif damage == 'duplicate':
        rows = list(csv.DictReader((release / 'manifest.csv').open()))
        rows[1] = rows[0]
        write_csv(release / 'manifest.csv', rows)
    else:
        p = release / 'answer_key/men_ground_truth.csv'
        write_csv(p, list(csv.DictReader(p.open()))[:1])
    with pytest.raises(SystemExit):
        loader.load_hf_events(release)


@pytest.mark.parametrize('text, expected', [
    ('ANSWER: A', 'A'), ('ANSWER: **shoot**', 'SHOOT'),
    ('ANSWER: A\nANSWER: B', 'B'), ('ANSWER: BANANA', None),
    ('ANSWER: NONE', None), ('ANSWER: SHOOTING', None),
    ('ANSWER: A\nANSWER: BANANA', None), ('No decision.', None),
])
def test_parser(text, expected):
    assert runner.parse_answer(text) == expected


def invoke(monkeypatch, release, out, replies, *extra):
    calls = []
    def ask(client, model, event, interval):
        calls.append(event.uid)
        return replies.get(event.uid, 'ANSWER: B')
    monkeypatch.setattr(runner, 'ask', ask)
    monkeypatch.setattr(runner, 'load_dotenv', lambda: None)
    monkeypatch.setenv('HF_TEST_KEY', 'not-a-real-key')
    monkeypatch.setitem(sys.modules, 'openai', SimpleNamespace(
        OpenAI=lambda **kw: SimpleNamespace(base_url=kw['base_url'] or 'https://api.openai.com/v1/')))
    monkeypatch.setattr(sys, 'argv', ['run_hf.py', '--hf', str(release), '--model', 'test',
                                     '--out', str(out), '--api-key-env', 'HF_TEST_KEY', *extra])
    status = 0
    try:
        runner.main()
    except SystemExit as exc:
        status = exc.code
    summaries = [json.loads(p.read_text()) for p in out.glob('test/*/summary.json')]
    return calls, status, summaries


def test_invalid_replies_count_and_failures_retry(release, tmp_path, monkeypatch):
    out = tmp_path / 'output'
    replies = {'men_event_0': 'Cannot decide.', 'men_event_1': None}
    calls, status, summaries = invoke(monkeypatch, release, out, replies)
    assert len(calls) == 2 and status == 1
    s = summaries[0]
    assert (s['n_selected'], s['n_scored'], s['n_invalid'], s['n_errored']) == (2, 1, 1, 1)
    assert s['mean_regret'] == pytest.approx(.2)
    calls, status, summaries = invoke(monkeypatch, release, out, {})
    assert calls == ['men_event_1'] and status == 0
    assert summaries[0]['n_scored'] == 2


def test_all_errors_and_corrupt_cache(release, tmp_path, monkeypatch):
    out = tmp_path / 'output'
    _, status, summaries = invoke(monkeypatch, release, out, {'men_event_0': None, 'men_event_1': None})
    assert status == 1 and summaries[0]['accuracy'] is None
    invoke(monkeypatch, release, out, {})
    next(out.glob('test/*/events/*.json')).write_text('{truncated')
    calls, status, _ = invoke(monkeypatch, release, out, {})
    assert len(calls) == 1 and status == 0


def test_configuration_and_input_changes_invalidate_cache(release, tmp_path, monkeypatch):
    out = tmp_path / 'output'
    assert len(invoke(monkeypatch, release, out, {})[0]) == 2
    assert invoke(monkeypatch, release, out, {})[0] == []
    assert len(invoke(monkeypatch, release, out, {}, '--base-url', 'https://example.com/v1')[0]) == 2
    Image.new('RGB', (8, 8), 'red').save(release / 'data/men/men_event_0/anon_map.png')
    assert invoke(monkeypatch, release, out, {})[0] == ['men_event_0']
    assert len(invoke(monkeypatch, release, out, {}, '--split', 'women')[0]) == 1
    assert len(invoke(monkeypatch, release, out, {}, '--split', 'all')[0]) == 3


def test_dry_run_without_key_or_sdk(release, tmp_path, monkeypatch):
    monkeypatch.setattr(runner, 'load_dotenv', lambda: None)
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    monkeypatch.setitem(sys.modules, 'openai', None)
    monkeypatch.setattr(sys, 'argv', ['run_hf.py', '--hf', str(release), '--model', 'test', '--dry-run'])
    runner.main()


@pytest.mark.parametrize('line, expected', [
    ('KEY=sk-abc123 # main key', 'sk-abc123'),
    ("KEY='AIza-xyz' # quoted", 'AIza-xyz'),
    ('export KEY="xai-1" #trailing', 'xai-1'),
    ('KEY=sk-ant-#hash-inside', 'sk-ant-#hash-inside'),
    ('KEY=tok  # spaced', 'tok'),
    ('KEY="a # b"', 'a # b'),
    ('KEY=  plain  ', 'plain'),
])
def test_dotenv_strips_inline_comments_and_quotes(line, expected, tmp_path, monkeypatch):
    import bench
    (tmp_path / '.env').write_text(line + '\n')
    monkeypatch.setattr(bench, 'HERE', tmp_path / 'eval')
    monkeypatch.delenv('KEY', raising=False)
    bench.load_dotenv()
    assert bench.os.environ['KEY'] == expected


def test_runner_sends_paper_inputs_and_prompt(release):
    e = loader.load_hf_events(release)[0]
    imgs = runner.images_for(e)
    assert imgs == [*e.frames, e.decision, e.anon_map]
    text = runner.build_prompt(e, 0.55)
    assert "2. FINAL FRAME" in text and "one every 0.55 seconds" in text
    assert "The teammates you can pass to are: A, B." in text


def test_old_download_without_decision_frame_is_refused(release):
    rows = list(csv.DictReader((release / 'manifest.csv').open()))
    for r in rows:
        r['decision'] = ''
    write_csv(release / 'manifest.csv', rows)
    e = loader.load_hf_events(release)[0]
    assert e.decision is None
    with pytest.raises(SystemExit):
        runner.images_for(e)


COMMITTED = Path(__file__).with_name('results') / 'anon_gpt-5.6-sol_0.55s' / 'events'


@pytest.mark.skipif(not COMMITTED.is_dir(), reason='committed runs not present')
def test_prompt_matches_committed_run_byte_for_byte(tmp_path):
    """The public runner's prompt must equal the stored prompt of the committed map-prompt run."""
    import glob
    for path in sorted(glob.glob(str(COMMITTED / '*.json')))[:25]:
        rec = json.loads(Path(path).read_text(encoding='utf-8'))
        gt = next(r for r in csv.DictReader(Path(__file__).with_name('ground_truth.csv').open(encoding='utf-8'))
                  if r['uid'] == rec['uid'])
        e = loader.HFEvent(uid=rec['uid'], split='men', stratum=rec['stratum'], anon_map=Path('m'),
                           clip=None, frames=tuple(Path(f'f{i}') for i in range(len(rec['inputs']['frames']))),
                           decision=Path('d'), attack_dir=gt['attack_dir'], astar=rec['astar'],
                           human=rec['human'], v_optimal=0.0, v_human=0.0, options=rec['options'])
        assert runner.build_prompt(e, rec['interval']) == rec['prompt'], rec['uid']
