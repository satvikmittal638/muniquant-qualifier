"""Read-only model comparison. No client, authentication or order methods."""
import math
from my_bot import Strategy, live_strategy, weekday_move
from backtest import metrics, replay


class HiddenRegime(Strategy):
    """Posterior mean of a latent slope with a daily chance of drawing a new slope."""
    def __init__(self, switch=.005, sigma=108., low=-60, high=90, dx=15,
                 risk_adjust=False, wed_open=True):
        super().__init__(risk_adjust=risk_adjust, wed_open=wed_open)
        self.grid=tuple(range(low,high+1,dx))
        self.weights=[1/len(self.grid)]*len(self.grid)
        self.switch=switch
        self.sigma=sigma

    def finish_day(self, weekday, day, moves):
        if len(moves)!=12:
            return
        super().finish_day(weekday,day,moves)
        y=sum(moves)-weekday_move(weekday,day)
        x=day.factor()
        w=[((1-self.switch)*p+self.switch/len(self.grid))*math.exp(-.5*((y-x*b)/self.sigma)**2)
           for p,b in zip(self.weights,self.grid)]
        self.weights=[p/sum(w) for p in w]
        self.beta=sum(b*p for b,p in zip(self.grid,self.weights))


def alternatives():
    return {'Original':(Strategy(),1),
            'Weekday original':(Strategy(production=False),1),
            'Weekday no scaling':(Strategy(production=False,risk_adjust=False),2),
            '120 no scaling':(Strategy(risk_adjust=False,wed_open=True),2),
            '60 no scaling':(Strategy(half_life=60,risk_adjust=False,wed_open=True),2),
            'Deployed one order':(live_strategy(),1),
            'Deployed two orders':(live_strategy(),2),
            'HMM one order':(HiddenRegime(),1),
            'HMM two orders':(HiddenRegime(),2),
            'HMM with scaling':(HiddenRegime(risk_adjust=True),2)}


def compare(bars):
    """Compare the same previously unseen bars. First entry follows bar zero."""
    from my_bot import warmup
    rows={}
    for name,(model,clips) in alternatives().items():
        warmup(model)
        positions=replay(model,bars,clips=clips)
        positions[0]=0
        rows[name]=(metrics(bars,positions),positions)
    return rows
