"""One bounded play session. All input goes through a checked, injectable port."""
from dataclasses import dataclass, replace
import time

import numpy as np

import board_plan as board
import game_screen as screen


@dataclass
class Frame:
    number: int
    when: float
    capture_ms: float
    image: np.ndarray
    screen: screen.Screen
    binding: dict | None = None


class Stop(RuntimeError):
    """Leave the board untouched until a new, verified plan exists."""


class Session:
    def __init__(self, port, journal, rules, options, clock=time.monotonic, sleep=time.sleep):
        self.port, self.journal, self.rules, self.options = port, journal, rules, options
        self.clock, self.sleep = clock, sleep
        self.deadline = clock() + options['max_seconds']
        self.index = 0
        self.last = self.identity = self.previous = None
        self.first_arrow_at = self.victory_at = None
        self.window_id = None
        self.reference = None
        self.help_checked = False
        self.probe_click = True
        self.revive_count = self.clicks = self.verified = 0
        self.next_entered = self.victory_observed = False
        self.hearts = None
        self.initial_state = None
        self.pending_control = None
        self.turn_layout = None

    def check_time(self):
        if self.clock() >= self.deadline:
            raise Stop('attempt_budget')

    def grab(self):
        self.check_time()
        t = self.clock()
        image, binding = self.port.capture()
        if binding is not None:
            identity = binding['hwnd'], binding['pid']
            if self.window_id is not None and identity != self.window_id:
                raise Stop('game_window_replaced')
            self.window_id = identity
        end = self.clock()
        self.index += 1
        f = Frame(self.index, end, round((end-t)*1000, 1), image, screen.classify(image), binding)
        if self.initial_state is None:
            self.initial_state = f.screen.state
        if getattr(self.last, 'screen', None) != f.screen:
            self.journal.frame(f, 'screen_state')
        self.last = f
        if self.pending_control is not None:
            self.note('after_input', f, intent=self.pending_control)
            self.pending_control = None
        return f

    def note(self, kind, f, **fields):
        self.journal.event(kind, frame=self.journal.frame(f, kind), **fields)

    def send(self, f, xy, target, **fields):
        if self.options['prepare_only']:
            if target not in ('help', 'close_help', 'zoom_in', 'zoom_out'):
                raise Stop('prepare_only_input_not_allowed:' + target)
        elif not self.options.get('start'):
            raise Stop('play_requires_explicit_start')
        self.check_time()
        if f is None or f is not self.last or self.clock() - f.when > .75:
            raise Stop('input_frame_expired')
        if self.options['prepare_only'] and f.screen.controls.get(target) != xy:
            raise Stop('prepare_only_control_mismatch:' + target)
        location = self.port.locate(f.binding, xy)
        seq = self.journal.event('input_intent', frame=self.journal.frame(f, 'before_input'),
                                 target=target, xy=xy, delivery=location, **fields)
        try:
            self.check_time()
            if self.clock() - f.when > .75:
                raise Stop('input_frame_expired')
        except Stop as exc:
            self.journal.event('input_cancelled', intent=seq, reason=str(exc))
            raise
        try:
            delivery = self.port.click(location)
        except (RuntimeError, OSError) as exc:
            self.journal.event('input_error', intent=seq, reason=str(exc))
            raise
        self.journal.event('input_dispatched', intent=seq, delivery=delivery)
        if not delivery.get('queued'):
            raise Stop('input_not_queued')
        return seq

    def control(self, f, name):
        self.note('control', f, control=name, found=name in f.screen.controls)
        pt = f.screen.controls.get(name)
        if pt is None:
            raise Stop('control_not_confirmed:' + name)
        self.pending_control = self.send(f, pt, name)
        return self.pending_control

    def _await(self, states, seconds):
        end = self.clock() + seconds
        while self.clock() < end:
            f = self.grab()
            if f.screen.state in states:
                return f
            self.sleep(.14)
        raise Stop('screen_transition_not_confirmed:' + ','.join(sorted(states)))

    def _remember_board(self, f):
        if f.screen.state != 'board':
            raise Stop('not_on_board:' + f.screen.state)
        if self.identity is None:
            self.identity = f.image
        elif not screen.same_level(self.identity, f.image):
            self.note('level_changed', f)
            raise Stop('unexpected_level_change')

    def recover(self, f):
        """No fixed ad duration: a real board always wins over 'wait for Close'."""
        if f.screen.state in ('timeout', 'no_hearts'):
            if self.options['prepare_only'] or self.revive_count >= self.options['revives']:
                raise Stop('revive_not_requested_or_limit:' + f.screen.state)
            if not self.help_checked and not self.options['rule_note'].strip():
                raise Stop('confirm_rules_before_revival')
            self.control(f, 'revive')
            self.revive_count += 1
            # A revive can fail to open an ad; do not keep clicking the same button.
            self.sleep(.22)
            f = self.grab()
        end = self.clock() + self.options['ad_seconds']
        last_control = None
        while self.clock() < end:
            name = f.screen.state
            if name in ('board', 'victory'):
                self.note('recovery_returned', f)
                if name == 'board':
                    self._remember_board(f)
                    self.hearts = f.screen.hearts
                    self.probe_click = True
                return f
            actionable = {'ad_reward': 'close_ad', 'ad_dialog': 'continue_ad'}.get(name)
            if actionable and last_control != actionable:
                self.control(f, actionable)
                last_control = actionable
            elif name == 'ad_wait':
                last_control = None
            # While rendering a transition or playing an ad, only observe.
            self.sleep(.25)
            f = self.grab()
        raise Stop('ad_transition_not_confirmed')

    def configure(self, f):
        if self.help_checked:
            return f
        if self.options['rule_note']:
            self.note('rule_confirmation', f, source='operator', note=self.options['rule_note'], rules=self.rules.record())
            if f.screen.state == 'help':
                self.control(f, 'close_help')
                f = self._await({'board'}, 2.5)
        elif f.screen.state == 'help' or 'help' in f.screen.controls:
            if f.screen.state != 'help':
                self._remember_board(f)
                self.control(f, 'help')
                f = self._await({'help'}, 2.5)
            rule = f.screen.rule
            self.note('rule_observed', f, matched=rule)
            if rule is None:
                raise Stop('unrecognized_help_read_saved_frame')
            if rule == 'count' and not self.rules.count_blocks:
                raise Stop('confirm_number_block_locations')
            if rule == 'giant' and not self.rules.giants:
                raise Stop('confirm_giant_footprint_and_direction')
            if rule == 'portal':
                self.rules = replace(self.rules, portal=True)
            elif rule in ('shark', 'star', 'turn'):
                self.rules = replace(self.rules, **{rule: True})
            elif rule == 'pacman':
                self.rules = replace(self.rules, form='pacman')
            self.note('rule_confirmation', f, source='matched_help', matched=rule, rules=self.rules.record())
            self.control(f, 'close_help')
            f = self._await({'board'}, 2.5)
        self._remember_board(f)
        self.help_checked = True
        if self.reference is not None:
            self.previous = self.seed_grid(f, self.reference)
            self.reference = None
            f = self.grab()
            self._remember_board(f)
        return f

    def seed_grid(self, current, image):
        reference_screen = screen.classify(image)
        if reference_screen.state != 'board' or not screen.same_level(image, current.image):
            raise Stop('reference_not_same_level')
        model, mode = board.recognize(image)
        if len(model['arrows']) < 3:
            raise Stop('reference_grid_has_insufficient_arrows')
        # Persist the reference itself, not just an external path that may move.
        self.index += 1
        f = Frame(self.index, self.clock(), 0, image, reference_screen)
        self.note('grid_reference', f, fit=mode, grid=model['grid'])
        return dict(objects=model['arrows'], grid=model['grid'])

    def analyze(self, f, previous):
        t = self.clock()
        try:
            result, mode = board.recognize(f.image, previous)
            model = board.snapshot(f.image, result, self.rules, mode)
            if self.rules.turn:
                layout = {tuple(round(value) for value in board._xy(model['grid'], ch['corner']))
                          for ch in model.get('turn_channels', ())}
                if self.turn_layout is None and not layout:
                    raise board.UncertainBoard('turn rule confirmed, but no complete channel is visible')
                if self.turn_layout is not None and not (len(layout) == len(self.turn_layout) and
                        all(any(max(abs(x-ox), abs(y-oy)) <= 2 for ox, oy in self.turn_layout)
                            for x, y in layout)):
                    raise board.UncertainBoard('turn channel layout changed without matching clearance evidence')
                self.turn_layout = layout
        except board.UncertainBoard as exc:
            self.note('analysis_unconfirmed', f, reason=str(exc), elapsed_ms=round((self.clock()-t)*1000, 1))
            raise
        mid = self.clock()
        p = board.plan(model)
        done = self.clock()
        ref = self.journal.plan(f, model, p, self.rules, round((mid-t)*1000, 1),
                                round((done-mid)*1000, 1), previous=previous)
        return model, p, ref

    def zoom(self, f, ready):
        """Only search a frozen board and keep the safest verified scale."""
        if not self.options['zoom_steps'] or self.revive_count or self.options.get('resume') or self.rules.turn:
            return f, ready
        if self.rules.portal_pairs or self.rules.count_blocks or self.rules.giants or self.rules.shark_box:
            return f, ready  # manually verified pixel anchors belong to one zoom
        if ready and board.quality(ready[0], ready[1], f.image)[0] and min(ready[0]['grid'][k] for k in ('dx','dy')) >= 18:
            return f, ready
        # Use two observations separated by a clock tick, not a guess based on hearts.
        initial_timer = screen.timer_patch(f.image)
        self.sleep(1.13)
        now = self.grab()
        self._remember_board(now)
        if not screen.same_timer(initial_timer, screen.timer_patch(now.image)):
            self.note('zoom_skipped', now, reason='timer_changed')
            return now, None
        f = now
        best, best_step, step = None, 0, 0
        if ready:
            best = board.quality(ready[0], ready[1], f.image)
        for _ in range(self.options['zoom_steps']):
            before = f
            self.control(f, 'zoom_in')
            self.sleep(.42)
            f = self.grab()
            self._remember_board(f)
            if not screen.same_timer(initial_timer, screen.timer_patch(f.image)):
                self.note('zoom_stopped', f, reason='timer_started')
                return f, None
            if not screen.board_changed(before.image, f.image):
                self.note('zoom_stopped', f, reason='no_scale_change')
                break
            step += 1
            try:
                trial = self.analyze(f, None)
                quality = board.quality(trial[0], trial[1], f.image)
            except board.UncertainBoard:
                trial, quality = None, None
            self.note('zoom_candidate', f, step=step, quality=quality)
            if quality is not None and (best is None or quality > best):
                best, best_step = quality, step
            if quality is not None and best_step == step and quality[0] and quality[-1] >= 18:
                break
            f = self.grab()  # do not issue a control from the now-old planning frame
            self._remember_board(f)
            if not screen.same_timer(initial_timer, screen.timer_patch(f.image)):
                return f, None
        while step > best_step:
            f = self.grab()
            self._remember_board(f)
            if not screen.same_timer(initial_timer, screen.timer_patch(f.image)):
                return f, None
            self.control(f, 'zoom_out')
            self.sleep(.42)
            after = self.grab()
            self._remember_board(after)
            if not screen.board_changed(f.image, after.image):
                raise Stop('zoom_restore_not_confirmed')
            f = after
            step -= 1
        self.note('zoom_selected', f, step=best_step, quality=best)
        # Always analyze the actual returned frame; do not reuse saved click coordinates.
        return f, None

    def _guard_health(self, f):
        self._remember_board(f)
        h = f.screen.hearts
        if self.hearts is None:
            self.hearts = h
        if h < self.hearts:
            self.note('heart_decrease', f, before=self.hearts, after=h)
            raise Stop('heart_decrease_cancelled_plan')
        # Accept a gain only after the UI matched a real heart in its slot.
        self.hearts = max(h, self.hearts)

    def batch(self, start, model, planned, ref):
        """Never carry a plan across a changed board or a failed fresh analysis."""
        guard = board.FrameGuard(start.image, model)
        remaining = set(guard.objects)
        done, pending = set(), {}
        sent = 0
        f = self.grab()

        checked = None

        def check(now):
            nonlocal checked
            if now.screen.state != 'board':
                return False
            self._guard_health(now)
            if checked is not None and checked[0] == now.number:
                return checked[1]
            checked = now.number, True
            for aid, (intent, t0, earliest, deadline, proof, action) in list(pending.items()):
                if guard.new_red(now.image, aid):
                    self.note('verification', now, intent=intent, action=aid, outcome='turned_red')
                    raise Stop('arrow_turned_red_cancelled_plan')
                states = guard.turn_states(now.image) if action.get('turns') else None
                state_evidence = {} if states is None else {'turn_states': sorted(states.items())}
                if now.when >= earliest:
                    clear = guard.cleared(now.image, aid) and guard.turn_clear(now.image, action, states)
                    if action.get('turns'):
                        clear = clear and not guard.ray_busy(now.image, action)
                    stamp = state_evidence.get('turn_states')
                    if clear:
                        if proof and proof[-1][1] != stamp:
                            proof = []
                        proof = proof + [(self.journal.frame(now, 'clear_candidate'), stamp)]
                    else:
                        proof = []
                    pending[aid] = intent, t0, earliest, deadline, proof, action
                    if len(proof) == 2:
                        self.note('verification', now, intent=intent, action=aid, outcome='target_absent',
                                  proof_frames=[item[0] for item in proof],
                                  latency_ms=round((now.when-t0)*1000, 1), **state_evidence)
                        self.verified += 1
                        done.add(aid)
                        del pending[aid]
                        continue
                if now.when >= deadline:
                    self.note('verification', now, intent=intent, action=aid, outcome='unconfirmed', **state_evidence)
                    checked = now.number, False
                    return False
            return True

        def finish_checks():
            nonlocal f
            while pending:
                if not check(f):
                    break
                if pending:
                    self.sleep(.11)
                    f = self.grab()
            self.note('batch_finished', f, plan=ref, sent=sent, verified=len(done), unresolved=sorted(pending))
            if pending and f.screen.state == 'board' and self.rules.form != 'pacman':
                raise Stop('unconfirmed_arrow_no_repeat')
            return f, sent, len(done)

        probe = self.options.get('probe_only')
        limit = 1 if self.probe_click or probe else self.options['batch']
        if self.rules.form == 'pacman':
            limit = min(limit, 3)
        elif model['shark']:
            limit = min(limit, 4)  # a launch can invalidate otherwise independent actions
        for action in planned['actions']:
            if sent >= limit:
                break
            if action.get('turns'):
                if probe != 'turn':
                    self.note('action_withheld', f, plan=ref, action=action['id'], reason='turn_probe_required')
                    continue
                if action['depends_on']:
                    continue
            elif probe == 'turn':
                continue
            aid = action['id']; a = guard.objects[aid]
            if not check(f):
                return finish_checks()
            deps = set(action['depends_on']) - done
            if deps - pending.keys():
                self.note('action_withheld', f, plan=ref, action=aid, reason='dependency_not_dispatched')
                continue
            # At one heart, only one input may be in flight. Reuse the verified
            # plan without running a full-board recognition after every click.
            while deps - done or (f.screen.hearts == 1 and pending):
                self.sleep(.11)
                f = self.grab()
                if not check(f):
                    return finish_checks()
            reason = guard.target(f.image, action, remaining)
            if reason:
                self.note('action_withheld', f, plan=ref, action=aid, reason=reason)
                return finish_checks()  # a changed target or scene invalidates the remaining plan
            if guard.ray_busy(f.image, action):
                self.note('action_withheld', f, plan=ref, action=aid, reason='visible_ray_occupancy')
                continue  # only independent, freshly verified alternatives may proceed
            if self.clock() - f.when > .48:
                # Evidence writing/guarding may have taken too long. The next
                # pass works from real pixels instead of an old click target.
                return finish_checks()
            route = {key: action[key] for key in ('turns', 'segments') if key in action}
            intent = self.send(f, action['xy'], 'arrow', plan=ref, action=aid,
                               ray=action['ray'], depends_on=action['depends_on'], **route)
            self.clicks += 1
            if self.first_arrow_at is None:
                self.first_arrow_at = self.clock()
            sent += 1
            remaining.discard(aid)
            t0 = self.clock()
            earliest = t0 + (.95 if self.rules.form == 'pacman' else .48)
            wait = max(1.65, min(7.0, 1.0 + .09*a.get('ncell', len(a['cells']))))
            pending[aid] = intent, t0, earliest, t0 + wait, [], action
            self.sleep(self.options['interval'])
            f = self.grab()
            self.note('after_input', f, intent=intent)
            if action['replan'] or limit == 1 or not check(f):
                break
        return finish_checks()

    def run(self):
        if not self.options['prepare_only'] and not self.options.get('start'):
            raise Stop('play_requires_explicit_start')
        f = self.grab()
        ready = None
        zoomed = False
        recovering = False
        idle = 0
        while True:
            self.check_time()
            name = f.screen.state
            if name == 'victory':
                self.victory_observed = True
                self.victory_at = f.when
                self.note('victory_observed', f)
                if self.options['next'] and not self.options['prepare_only']:
                    self.control(f, 'next_level')
                    new = self._await({'board'}, 5)
                    if self.identity is not None and screen.same_level(self.identity, new.image):
                        raise Stop('next_level_not_confirmed')
                    self.next_entered = True
                    self.note('next_level_observed', new)
                return 'victory_observed', 'screen_confirmed'
            if name in ('timeout','no_hearts','ad_wait','ad_dialog','ad_reward'):
                if self.options['prepare_only'] or self.options.get('probe_only'):
                    raise Stop('prepare_only_no_revival' if self.options['prepare_only'] else 'probe_only_no_recovery')
                f = self.recover(f)
                ready = None
                recovering = True
                continue
            if name not in ('board', 'help'):
                raise Stop('unrecognized_screen:' + name)
            if not self.help_checked:
                f = self.configure(f)
            self._guard_health(f)
            try:
                if ready is None:
                    ready = self.analyze(f, self.previous)
            except board.UnsupportedBoard:
                raise
            except board.UncertainBoard as exc:
                self.note('no_plan', f, reason=str(exc))
            if not zoomed and not recovering:
                zoomed = True
                f, ready = self.zoom(f, ready)
                if ready is None:
                    continue
            elif not zoomed:
                zoomed = True
            if self.options['prepare_only']:
                if ready is None or not board.ready_to_play(ready[0], ready[1], f.image):
                    raise Stop('prepare_no_verified_model')
                return 'prepared', 'no_board_input'
            if ready is None:
                idle += 1
                if idle >= self.options['idle_rounds']:
                    raise Stop('no_verified_model')
                self.sleep(.3)
                f = self.grab()
                continue
            model, p, ref = ready
            ready = None
            if self.options.get('probe_only') == 'turn' and not any(
                    a.get('turns') and not a['depends_on'] for a in p['actions']):
                self.note('waiting_for_verified_plan', f, plan=ref, reason='no_clear_turn_probe')
                raise Stop('no_clear_turn_probe')
            if not p['actions'] or not board.ready_to_play(model, p, f.image):
                self.note('waiting_for_verified_plan', f, plan=ref,
                          reason='model_gate' if p['actions'] else 'no_actions')
                idle += 1
                if idle >= self.options['idle_rounds']:
                    raise Stop('no_confirmed_progress')
                self.sleep(.36)
                f = self.grab()
                continue
            self.previous = model  # keep the last usable spacing, not a rejected fit
            f, sent, verified = self.batch(f, model, p, ref)
            if sent and self.options.get('probe_only') and f.screen.state != 'victory':
                if verified:
                    return 'probe_verified', 'single_arrow_absence_confirmed'
                raise Stop('probe_result_not_confirmed:' + f.screen.state)
            if verified:
                self.probe_click = False
            idle = 0 if verified else idle + 1
            if idle >= self.options['idle_rounds'] and f.screen.state == 'board':
                raise Stop('no_confirmed_progress')
