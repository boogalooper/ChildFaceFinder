"""Small desktop runner for the local clustering comparison."""
import os
import queue
import sys
import threading
import traceback
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog


def main():
    root = tk.Tk()
    root.title('ChildFaceFinder — сравнение кластеризации 4.11')
    root.geometry('840x540')
    root.minsize(650,400)
    try:
        from clustering_compare import load_cached, compare, save_report
        from user_settings import load_user_settings
        from app import QUALITY_PRESETS
        saved = load_user_settings()
        preset = QUALITY_PRESETS.get(saved.get('quality_preset'), QUALITY_PRESETS['Нормальный'])
        def number(name, default):
            return float(str(saved.get(name, default)).replace(',','.'))
        options = dict(threshold=number('match_threshold',.45), margin=number('ambiguity_margin',.04),
                       min_face_px=preset['min_face_px'],blur_threshold=preset['blur_threshold'])
        recursive = bool(saved.get('recursive',True))
    except Exception:
        messagebox.showerror('Ошибка запуска',traceback.format_exc(),parent=root)
        root.destroy()
        return
    folder_var = tk.StringVar(value=sys.argv[1] if len(sys.argv)>1 and Path(sys.argv[1]).is_dir() else saved.get('photo_folder',''))
    pane=ttk.Frame(root,padding=12); pane.pack(fill='both',expand=True)
    ttk.Label(pane,text='Папка съёмки (с актуальным кэшем максимального режима без эталонов)').pack(anchor='w')
    line=ttk.Frame(pane); line.pack(fill='x',pady=(4,8))
    entry=ttk.Entry(line,textvariable=folder_var); entry.pack(side='left',fill='x',expand=True)
    def browse():
        chosen=filedialog.askdirectory(parent=root,initialdir=folder_var.get() or None)
        if chosen: folder_var.set(chosen)
    browse_btn=ttk.Button(line,text='Обзор…',command=browse); browse_btn.pack(side='left',padx=(6,0))
    ttk.Label(pane,text=f"Порог {options['threshold']:.3f}; отрыв {options['margin']:.3f}; минимальный размер {options['min_face_px']} px; "
              f"резкость {options['blur_threshold']}; вложенные папки: {'да' if recursive else 'нет'}",wraplength=790).pack(anchor='w')
    ttk.Label(pane,text='Без нейросетевого анализа, XMP и изменения каталога людей. Настройки берутся из основной программы.',wraplength=790).pack(anchor='w',pady=(4,8))
    logframe=ttk.Frame(pane); logframe.pack(fill='both',expand=True)
    logbox=tk.Text(logframe,wrap='word',state='disabled',font=('Consolas',10)); logbox.pack(side='left',fill='both',expand=True)
    scroll=ttk.Scrollbar(logframe,command=logbox.yview); scroll.pack(side='right',fill='y'); logbox.configure(yscrollcommand=scroll.set)
    controls=ttk.Frame(pane); controls.pack(fill='x',pady=(8,0))
    events=queue.Queue(); stop=threading.Event(); running=False; report=None
    def append(s):
        logbox.configure(state='normal'); logbox.insert('end',str(s)+'\n'); logbox.see('end'); logbox.configure(state='disabled')
    def cancel():
        if stop.is_set(): raise RuntimeError('Сравнение отменено')
    def run(folder):
        logs=[]
        def log(s):
            logs.append(str(s)); events.put(('log',str(s)))
        def choose(keys):
            answer=queue.Queue(); events.put(('choose',(keys,answer)))
            while True:
                cancel()
                try: return answer.get(timeout=.1)
                except queue.Empty: pass
        try:
            analyses,key=load_cached(folder,recursive,cancel,choose,log)
            result=compare(analyses,folder,cancel=cancel,log=log,**options)
            cancel()
            output=save_report(folder,key,options,result,logs)
            events.put(('done',output))
        except Exception as exc:
            events.put(('error',str(exc) if stop.is_set() or isinstance(exc,ValueError) else traceback.format_exc()))
    def start():
        nonlocal running,report
        folder=Path(folder_var.get().strip()).expanduser()
        if not folder_var.get().strip() or not folder.is_dir():
            messagebox.showerror('Папка','Выберите папку съёмки.',parent=root); return
        stop.clear(); running=True; report=None
        for btn in (start_btn,browse_btn,open_btn,entry): btn.configure(state='disabled')
        cancel_btn.configure(state='normal'); progress.start(15)
        logbox.configure(state='normal'); logbox.delete('1.0','end'); logbox.configure(state='disabled')
        threading.Thread(target=run,args=(folder.resolve(),),daemon=True).start()
    def finish():
        nonlocal running
        running=False; progress.stop()
        for btn in (start_btn,browse_btn,entry): btn.configure(state='normal')
        cancel_btn.configure(state='disabled')
    def pump():
        nonlocal report
        try:
            while True:
                kind,value=events.get_nowait()
                if kind=='log': append(value)
                elif kind=='choose':
                    keys,answer=value
                    index=simpledialog.askinteger('Профиль кэша','Выберите номер единого профиля:\n'+'\n'.join(f'{i+1}: {k}' for i,k in enumerate(keys)),minvalue=1,maxvalue=len(keys),parent=root)
                    answer.put(keys[index-1] if index else None)
                elif kind=='done':
                    report=value; append('\nОтчёт: '+str(value)); finish(); open_btn.configure(state='normal')
                elif kind=='error':
                    append('\n'+value); finish()
        except queue.Empty: pass
        root.after(100,pump)
    def open_report():
        if report is not None:
            try: os.startfile(str(report))
            except OSError as exc: messagebox.showerror('Отчёт',str(exc),parent=root)
    def close():
        if running:
            if messagebox.askyesno('Закрыть','Отменить сравнение?',parent=root): stop.set()
            return
        root.destroy()
    start_btn=ttk.Button(controls,text='Сравнить',command=start); start_btn.pack(side='left')
    cancel_btn=ttk.Button(controls,text='Стоп',command=stop.set,state='disabled'); cancel_btn.pack(side='left',padx=6)
    open_btn=ttk.Button(controls,text='Открыть отчёт',command=open_report,state='disabled'); open_btn.pack(side='right')
    progress=ttk.Progressbar(controls,mode='indeterminate'); progress.pack(side='left',fill='x',expand=True,padx=10)
    root.protocol('WM_DELETE_WINDOW',close)
    root.bind('<Escape>',lambda _: stop.set() if running else None)
    root.after(100,pump); root.mainloop()


if __name__=='__main__':
    main()
