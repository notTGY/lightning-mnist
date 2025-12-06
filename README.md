# lightning mnist

## Install
```
uv sync
```

## Train
```
uv run trainer.py
```


## Test
```
uv run test.py <Best path from trainer.py>
```

## Tensorboard
```
uvx tensorboard --bind_all  --logdir . 
```

![tensorboard](./tensorboard.png)
