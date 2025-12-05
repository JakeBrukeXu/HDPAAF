
from utils_MM_V2 import *
import torch.nn as nn

CUDA = torch.cuda.is_available()
device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
mask = 0


def train_one_epoch(data_loader, net, loss_fn, optimizer, args):
    net.train()
    tl = Averager()
    pred_train = []
    act_train = []
    for i, (x_batch, y_batch) in enumerate(data_loader):
        if args.model == 'MAET':
            batch = x_batch.shape[0]
            if args.modality == 'Multimodal':
                x_batch_eeg = x_batch[:, :, 0:14, :]
                x_batch_ecg = x_batch[:, :, 14:16, :]
                x_batch_eeg = np.reshape(x_batch_eeg, (batch, 70))
                x_batch_ecg = np.reshape(x_batch_ecg, (batch, 10))

                if CUDA:
                    x_batch_eeg, y_batch = x_batch_eeg.to(device), y_batch.to(device)
                    x_batch_ecg = x_batch_ecg.to(device)

                out = net(x_batch_eeg, x_batch_ecg)
            else:
                x_batch_eeg = x_batch[:, :, 0:14, :]
                x_batch_eeg = np.reshape(x_batch_eeg, (batch, 70))
                if CUDA:
                    x_batch_eeg, y_batch = x_batch_eeg.to(device), y_batch.to(device)

                out = net(x_batch_eeg)
        else:
            if CUDA:
                x_batch, y_batch = x_batch.to(device), y_batch.to(device)

            out = net(x_batch)

        loss = loss_fn(out, y_batch)
        _, pred = torch.max(out, 1)
        tl.add(loss.item())
        pred_train.extend(pred.data.tolist())
        act_train.extend(y_batch.data.tolist())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return tl.item(), pred_train, act_train


def predict(data_loader, net, loss_fn, args):
    net.eval()
    pred_val = []
    act_val = []
    vl = Averager()
    with torch.no_grad():
        for i, (x_batch, y_batch) in enumerate(data_loader):
            if args.model == 'MAET':
                batch = x_batch.shape[0]
                if args.modality == 'Multimodal':
                    x_batch_eeg = x_batch[:, :, 0:14, :]
                    x_batch_ecg = x_batch[:, :, 14:16, :]
                    x_batch_eeg = np.reshape(x_batch_eeg, (batch, 70))
                    x_batch_ecg = np.reshape(x_batch_ecg, (batch, 10))

                    if CUDA:
                        x_batch_eeg, y_batch = x_batch_eeg.to(device), y_batch.to(device)
                        x_batch_ecg = x_batch_ecg.to(device)

                    out = net(x_batch_eeg, x_batch_ecg)
                else:
                    x_batch_eeg = x_batch[:, :, 0:14, :]
                    x_batch_eeg = np.reshape(x_batch_eeg, (batch, 70))
                    if CUDA:
                        x_batch_eeg, y_batch = x_batch_eeg.to(device), y_batch.to(device)

                    out = net(x_batch_eeg)
            else:
                label = y_batch
                test_data = x_batch
                if CUDA:
                    x_batch, y_batch = x_batch.to(device), y_batch.to(device)

                out = net(x_batch)
            loss = loss_fn(out, y_batch)
            _, pred = torch.max(out, 1)
            vl.add(loss.item())
            pred_val.extend(pred.data.tolist())
            act_val.extend(y_batch.data.tolist())

    return vl.item(), pred_val, act_val


def set_up(args):
    set_gpu(args.gpu)
    ensure_path(args.save_path)
    torch.manual_seed(args.random_seed)
    torch.backends.cudnn.deterministic = True


def train(args, data_train, label_train, data_val, label_val, subject, fold):
    seed_all(args.random_seed)
    save_name = '_sub' + str(subject) + '_fold' + str(fold)
    set_up(args)

    train_loader = get_dataloader(data_train, label_train, args.batch_size)

    val_loader = get_dataloader(data_val, label_val, args.batch_size)

    model = get_model(args)
    if CUDA:
        model = model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    if args.LS:
        loss_fn = LabelSmoothing(args.LS_rate)
    else:
        loss_fn = nn.CrossEntropyLoss()



    trlog = {}
    trlog['args'] = vars(args)
    trlog['train_loss'] = []
    trlog['val_loss'] = []
    trlog['train_acc'] = []
    trlog['val_acc'] = []
    trlog['max_acc'] = 0.0
    trlog['F1'] = 0.0

    timer = Timer()


    for epoch in range(1, args.max_epoch + 1):

        loss_train, pred_train, act_train = train_one_epoch(
            data_loader=train_loader, net=model, loss_fn=loss_fn, optimizer=optimizer, args = args)

        acc_train, f1_train, _ = get_metrics(y_pred=pred_train, y_true=act_train)
        print('epoch {}, loss={:.4f} acc={:.4f} f1={:.4f}'
              .format(epoch, loss_train, acc_train, f1_train))

        loss_val, pred_val, act_val = predict(
            data_loader=val_loader, net=model, loss_fn=loss_fn, args = args
        )
        acc_val, f1_val, _ = get_metrics(y_pred=pred_val, y_true=act_val)
        print('epoch {}, val, loss={:.4f} acc={:.4f} f1={:.4f}'.
              format(epoch, loss_val, acc_val, f1_val))

        if acc_val > trlog['max_acc']:
            trlog['max_acc'] = acc_val
            trlog['F1'] = f1_val
        elif acc_val == trlog['max_acc']:
            if f1_val >= trlog['F1']:
                trlog['F1'] = f1_val



        trlog['train_loss'].append(loss_train)
        trlog['train_acc'].append(acc_train)
        trlog['val_loss'].append(loss_val)
        trlog['val_acc'].append(acc_val)

        print('ETA:{}/{} Modality:{} | SUB:{} FOLD:{}  MAX_ACC:{}'.format(timer.measure(), timer.measure(epoch / args.max_epoch), args.modality,
                                                 subject, fold, trlog['max_acc']))
        print('------------------------------------------------------------')
        if trlog['max_acc'] == 1.0:
            break

    return trlog['max_acc'], trlog['F1']

