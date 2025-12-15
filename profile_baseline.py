"""
Скрипт для профилирования базовой версии и определения узких мест производительности.
"""
import cProfile
import pstats
import io
from main import main

if __name__ == '__main__':
    # Создаем профилировщик
    profiler = cProfile.Profile()
    
    # Запускаем профилирование
    profiler.enable()
    main()
    profiler.disable()
    
    # Сохраняем результаты профилирования
    s = io.StringIO()
    ps = pstats.Stats(profiler, stream=s)
    ps.sort_stats('cumulative')
    ps.print_stats(30)  # Топ 30 функций по времени
    
    # Выводим результаты
    print("\n" + "=" * 60)
    print("PROFILING RESULTS (Top 30 functions by cumulative time)")
    print("=" * 60)
    print(s.getvalue())
    
    # Сохраняем в файл
    with open('baseline_profile.txt', 'w') as f:
        f.write("Baseline Profiling Results\n")
        f.write("=" * 60 + "\n")
        f.write(s.getvalue())
    
    print("\nProfiling results saved to baseline_profile.txt")

