import traceback
import re
from pathlib import Path

from dialop.envs import DialogueEnv, GameError
from dialop.games.optimization import OptimizationGame
from dialop.templates import OptimizationPromptTemplate

class OptimizationEnv(DialogueEnv):

    def __init__(self):
        self.players = ["player-1", "player-2"]
        instrs = (Path(__file__).parent / "data/optimization.txt").read_text()
        self.instructions = [instrs, instrs]

    def reset(self, game_state=None):
        if game_state is not None:
            self.game = OptimizationGame.create_from_game_state(game_state)
            self.game.action_log = game_state["action_log"]
        else:
            self.game = OptimizationGame({})
            self.game.reset()
        # Compute score range
        self.best_score = self.game.best_assignment_reward
        self.num_msgs = 0
        obss = self._init_from_action_log()
        return {**obss,
                "turn_player": self.players[self.game.turn_player],
                "done": False}

    def step(self, message):
        if self.game.terminated:
            raise GameError("Episode has ended. Reset first.")
        done = False
        reward = 0
        info = {"num_msgs": self.num_msgs, "invalid_action": False}
        actor = self.game.turn_player
        player = self.players[actor]
        try:
            m = self._parse_message(
                    message,
                    can_propose=True,
                    can_respond=True,
                    must_respond=(self.game.proposal is not None)
                    )
            type_ = m["mtype"]
            content = m["msg"]
            if type_ in ("accept", "reject") and content:
                raise GameError("Accept/reject cannot contain extra text.")
            if type_ == "message":
                if player == "player-1":
                    obss = [message, f"\nPartner:{message}"]
                else:
                    obss = [f"\nPartner:{message}", message]
                self.game.message({
                        "data": content,
                        "from_player": self.game.turn_player,
                        "type": "utterance",
                })
            elif type_ == "propose":
                obss = self._propose(content)
            elif type_ == "accept" or type_ == "reject":
                done, game_infos = self._proposal_response(
                    type_ == "accept",
                    self.game.turn_player)
                info.update({
                    "score": self.game.proposal_reward,
                    "score_norm": (
                        self.game.proposal_reward / self.game.best_assignment_reward
                        if self.game.best_assignment_reward > 0 else 0.0
                    ),
                })
                if type_ == "accept" and done:
                    reward = float(info["score_norm"])
                obss = ["", ""]
                obss[actor] = f" [{type_}]"
                obss[1 - actor] = f"\nPartner: [{type_}]"
            else:
                raise GameError(f"Message type not found for: {message}.")
            self.num_msgs += 1
            info["num_msgs"] = self.num_msgs
        except GameError as e:
            info["invalid_action"] = True
            info["error"] = str(e)
            obss = ["", ""]
            obss[self.game.turn_player] = f"{message}\nError: {str(e)}"
        except Exception as e:
            print(f"!!! {traceback.format_exc()}")
            return {
                **{p: "error" for p in self.players},
                "done": False,
                "reward": 0,
                "turn_player": self.players[self.game.turn_player]
            }, True
        obss = {self.players[i]: obs for i, obs in enumerate(obss)}
        obss.update({
            "turn_player": self.players[self.game.turn_player],
            "done": done,
            "reward": reward,
            "info": info,
        })
        return obss, False

    def _propose(self, message):
        proposal = self._parse_proposal(message)
        self.game.propose(None, self.game.turn_player, proposal_ids=proposal)
        proposer = 1 - self.game.turn_player
        obss = ["", ""]
        obss[proposer] = message
        obss[self.game.turn_player] = (
            f"\nPartner: {message}"
            f"\nYou can output one of these choices: [accept] or [reject]")
        return obss

    def _init_from_action_log(self):
        obss = {}
        for i, player in enumerate(self.players):
            table = "\n".join([",".join(map(str, row)) for row in self.game.tables[i]])
            obss[player] = OptimizationPromptTemplate.render(
                table=table,
                messages=self.game.action_log,
                player_id=i,
                any=any,
            ).rstrip()
        return obss

    def _word_overlap_search(self, options, item):
        item_words = item.split(" ")
        scores = {}
        for option in options:
            scores[option] = 0
            option_words = option.split(" ")
            for word in option_words:
                if word in item_words:
                    scores[option] += 1
        return max(scores, key=scores.get)

    def _parse_proposal(self, message):
        lines = [line.strip() for line in
                 re.split(r"\r?\n|<br\s*/?>", message) if line.strip()]
        n = self.game.num_rows
        if len(lines) != n + 1 or lines[0] != "Proposal:":
            raise GameError(
                f"Start with 'Proposal:' and provide exactly {n} assignments."
            )
        workers = self.game.WORKERS[:n]
        tasks = self.game.TASKS[:self.game.num_cols]
        pairs = []
        for line in lines[1:]:
            line = re.sub(r"^\s*(?:&emsp;\s*)?-\s*", "", line)
            if ":" not in line:
                raise GameError("Each line must be 'Paper: Reviewer'.")
            task, worker = (x.strip().casefold() for x in line.rsplit(":", 1))
            task_ids = [i for i, t in enumerate(tasks) if task in (
                t.strip().casefold(), t.split(":", 1)[0].strip().casefold()
            )]
            worker_ids = [i for i, w in enumerate(workers)
                          if worker == w.strip().casefold()]
            if len(task_ids) != 1 or len(worker_ids) != 1:
                raise GameError(f"Unknown or ambiguous paper/reviewer: {line}")
            pairs.append((worker_ids[0], task_ids[0]))
        try:
            return self.game.table.validate_assignment(pairs)
        except ValueError as exc:
            raise GameError(str(exc)) from exc
